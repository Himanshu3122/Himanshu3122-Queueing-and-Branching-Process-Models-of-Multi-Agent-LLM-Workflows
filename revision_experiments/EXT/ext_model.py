"""Extended model: service classes and a run-level service factor (author-initiated revision, see EXT/README.md).

The original model draws every LLM service time independently from one lognormal distribution. The replays
(Sec. 6.6 of the paper) show two missing effects: environments with different service levels pooled into one
distribution, and runs that are slow or fast throughout. This module adds both, reusing the original pool,
fork-join, retry and step-mixture code unchanged:

* **classes**: the task latency of successful tasks is a mixture over classes c with weights
  share_c * P_s,c, each class with its own step law, failure probability, retry cap and service mean/CV.
  The LLM and tool pools are shared, so the wait distribution is the one of the original model for the
  pooled workload (same load, same marginal service mean and CV).
* **run-level factor**: within class c, the LLM service time of every attempt of a run is U * X with
  log U ~ N(-tau2/2, tau2) (E[U] = 1) drawn once per run, and X lognormal with CV c_w, where
  (1 + c_w^2)(1 + c_U^2) = 1 + c^2 keeps the marginal CV c of the class, c_U^2 = exp(tau2) - 1.
  The latency is the mixture over U, evaluated by Gauss-Hermite quadrature (GH_NODES nodes).
  tau2 = log(1 + c_U^2) is estimated from the calibration sample by the moment estimator behind the paper's Dep. ratio (run_factor_tau2).


With one class and tau2 = 0 the prediction equals agentq.model.predict (checked by self_test()).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentq.config import SystemConfig
from agentq.grid import Grid, convolve, summarize
from agentq.model import ModelOptions, _join_pmf, _mixture_of_powers, predict, tool_arrival_scv
from agentq.queueing import response_pmf, service_pmf, wait_parameters, wait_pmf
from agentq.structure import pool_loads

GH_NODES = 11


@dataclass(frozen=True)
class ServiceClass:
    share: float                 # share of tasks (before the success tilt)
    step_pmf: tuple[float, ...]  # P(N = n), n = 1..
    failure_prob: float
    max_retries: int
    mean_service: float          # marginal mean LLM service time of the class (s)
    cv: float                    # marginal CV of the class
    tau2: float = 0.0            # variance of log of the run-level factor
    fanout: float = 1.0
    fanout_kind: str = "fixed"


def run_factor_tau2(runs: list[np.ndarray]) -> float:
    """tau2 = log(1 + c_U^2) from the moment estimator of the between-run variance of mean service time.

    Var_between = Var_r(mean_r S) - s_w^2 * mean_r(1/n_r) (the excess that the paper's Dep. ratio measures),
    c_U^2 = Var_between / E[S]^2, floored at 0. Works on the linear scale, so zero step times are allowed.
    """
    runs = [np.asarray(r, float) for r in runs if len(r) >= 1]
    multi = [r for r in runs if len(r) >= 2]
    if len(runs) < 3 or not multi:
        return 0.0
    means = np.array([r.mean() for r in runs])
    n = np.array([len(r) for r in runs], float)
    sw2 = sum(((r - r.mean()) ** 2).sum() for r in multi) / sum(len(r) - 1 for r in multi)  # within-run variance
    m = float(np.concatenate(runs).mean())
    cu2 = max(0.0, means.var(ddof=1) - sw2 * np.mean(1.0 / n)) / m**2
    return float(np.log1p(cu2))


def _gh(tau2: float, nodes: int):
    if tau2 <= 0:
        return np.array([1.0]), np.array([1.0])
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    return np.exp(-tau2 / 2.0 + np.sqrt(tau2) * x), w


def _class_task_pmf(c: ServiceClass, wait: np.ndarray, r_t: np.ndarray | None, grid: Grid, fold: bool,
                    nodes: int) -> tuple[np.ndarray, float]:
    """Success-conditioned task latency pmf of one class, mixed over the run factor; also returns P_s."""
    cu2 = np.expm1(c.tau2) if c.tau2 > 0 else 0.0
    cw = float(np.sqrt(max((1.0 + c.cv**2) / (1.0 + cu2) - 1.0, 0.05**2)))
    p, r = c.failure_prob, c.max_retries
    w_att = np.array([p**i * (1.0 - p) for i in range(r + 1)])
    w_att /= w_att.sum()
    s = 1.0 - p ** (r + 1)
    pi = np.asarray(c.step_pmf, float)
    w_steps = pi * s ** np.arange(1, pi.size + 1)
    ps = float(w_steps.sum())
    w_steps = w_steps[: np.flatnonzero(w_steps)[-1] + 1] / w_steps.sum()
    us, ws = _gh(c.tau2, nodes)
    out = np.zeros(grid.n)
    for u, wu in zip(us, ws):
        r_l = convolve(wait, service_pmf(u * c.mean_service, cw if c.tau2 > 0 else c.cv, grid), fold)
        if c.fanout == 0 or r_t is None:
            attempt = r_l
        else:
            attempt = convolve(r_l, _join_pmf(r_t, c.fanout, c.fanout_kind), fold)
        step = _mixture_of_powers(attempt, w_att, fold)
        out += wu * _mixture_of_powers(step, w_steps, fold)
    return out, ps


def ext_predict(system: SystemConfig, classes: list[ServiceClass], task_rate: float, opts: ModelOptions,
                use_queueing: bool = True, nodes: int = GH_NODES) -> dict:
    """p50/p95/p99/mean of successful-task latency. ``system`` gives the pools and the pooled calibration
    that sets the load and the marginal service moments of the wait, exactly as in the original model."""
    grid, fold = opts.grid, opts.fold_tail
    if use_queueing:
        loads = pool_loads(system, task_rate)
        wp = wait_parameters(loads.llm_arrival_rate, system.llm.mean_service, system.llm.cv, system.llm.servers, opts.ca2)
        if wp is None:
            return {"stable": False}
        wait = wait_pmf(wp, grid)
        ca2_t = tool_arrival_scv(system.workflow.fanout, system.workflow.fanout_kind) if opts.tool_ca2 == "batch" else (opts.tool_ca2 if opts.tool_ca2 is not None else opts.ca2)
        r_t = response_pmf(loads.tool_arrival_rate, system.tool.mean_service, system.tool.cv, system.tool.servers,
                           grid, float(ca2_t))
    else:
        wait = np.zeros(grid.n)
        wait[0] = 1.0
        r_t = service_pmf(system.tool.mean_service, system.tool.cv, grid)
    total = np.zeros(grid.n)
    norm = 0.0
    for c in classes:
        pmf, ps = _class_task_pmf(c, wait, r_t, grid, fold, nodes)
        total += c.share * ps * pmf
        norm += c.share * ps
    total /= norm
    st = summarize(total, grid)
    return {"stable": True, **{k: st[k] for k in ("mean", "p50", "p95", "p99")}}


def self_test(system: SystemConfig, task_rate: float, opts: ModelOptions) -> float:
    """Largest relative difference between ext_predict (one class, tau2 = 0) and agentq.model.predict."""
    wf = system.workflow
    c = ServiceClass(1.0, tuple(wf.step_pmf), wf.failure_prob, wf.max_retries, system.llm.mean_service,
                     system.llm.cv, 0.0, wf.fanout, wf.fanout_kind)
    a = ext_predict(system, [c], task_rate, opts)
    b = predict(system, task_rate, opts).to_dict()
    return max(abs(a[k] / b[k] - 1) for k in ("mean", "p50", "p99"))
