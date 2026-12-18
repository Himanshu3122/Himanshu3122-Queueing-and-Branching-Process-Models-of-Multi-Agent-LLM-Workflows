"""Task-level congestion correction: correlated LLM-pool waits within a task (author-initiated, Sec. 6.8).

The model convolves the waits of a task's requests as if they were independent. In the replays they are
positively correlated: a task that meets a busy period waits at many of its steps (Table tab:waitdiag).
This module keeps every marginal of the model and adds that correlation, with no fitted parameter:

1. Correlation between two waits of a task that are m requests apart: the autocorrelation, at lag m*Delta,
   of the excess queue (Q - k)^+ of the M/M/k birth-death process with the pool's arrival rate, servers and
   mean service time. It is computed exactly from the spectral decomposition of the (truncated) generator.
   Delta is the model's mean time between two requests of a task: mean LLM response + mean tool join.
2. For a task with N requests the variance of its total wait is N sigma^2 D_N, with
   D_N = 1 + 2 sum_{m=1}^{N-1} (1 - m/N) r_m. A shared factor V (E[V] = 1) per task, with the waits
   W_i = V X_i, reproduces this variance when Var(V) = v_N = sigma^2 (D_N - 1) / ((N - 1) E[W]^2).
   V is lognormal; given V = u, a positive wait is exponential with mean u times the model's.
3. The task latency of the success-tilted step mixture (Eq. (3)) is evaluated per group of step counts
   with similar v_N (BINS groups) and integrated over V by Gauss-Hermite quadrature (NODES nodes).
   It combines with the service classes and the run-level service factor of ext_model.

The arrival variability of Eq. (1) is left at c_a^2 = 1; Sec. 6.8 shows that the mean wait is also too
small, but no parameter-free estimate of the needed c_a^2 was found, so that part stays uncorrected.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal

from agentq.config import SystemConfig
from agentq.grid import Grid, convolve, mean as pmf_mean, summarize
from agentq.model import ModelOptions, _join_pmf, _mixture_of_powers
from agentq.queueing import WaitParameters, response_pmf, service_pmf, wait_parameters, wait_pmf
from agentq.structure import pool_loads

from ext_model import ServiceClass, _gh

NODES = 7
RUN_NODES = 7
BINS = 6


def mmk_excess_acf(lam: float, mu: float, k: int, lags: np.ndarray) -> np.ndarray:
    """Autocorrelation of (Q - k)^+ for the stationary M/M/k queue at the given time lags."""
    rho = lam / (k * mu)
    n_max = int(k + np.ceil(np.log(1e-13) / np.log(rho)) + 20)
    n = np.arange(n_max + 1)
    b = np.full(n_max + 1, lam)
    b[-1] = 0.0
    d = np.minimum(n, k) * mu
    logp = np.concatenate([[0.0], np.cumsum(np.log(b[:-1]) - np.log(d[1:]))])
    pi = np.exp(logp - logp.max())
    pi /= pi.sum()
    w, v = eigh_tridiagonal(-(b + d), np.sqrt(b[:-1] * d[1:]))
    f = np.maximum(n - k, 0).astype(float)
    g = f - (pi * f).sum()
    var = (pi * g * g).sum()
    if var <= 0:
        return np.zeros(len(lags))
    c2 = ((np.sqrt(pi) * g) @ v) ** 2
    return np.array([float((np.exp(w * t) * c2).sum() / var) for t in np.atleast_1d(lags)])


def _attempt_pmfs(c: ServiceClass, wait, r_t, grid, fold, u_run, cw):
    r_l = convolve(wait, service_pmf(u_run * c.mean_service, cw, grid), fold)
    if c.fanout == 0 or r_t is None:
        return r_l
    return convolve(r_l, _join_pmf(r_t, c.fanout, c.fanout_kind), fold)


def congestion_predict(system: SystemConfig, classes: list[ServiceClass], task_rate: float, opts: ModelOptions,
                       nodes: int = NODES, run_nodes: int = RUN_NODES, bins: int = BINS,
                       correlate: bool = True) -> dict:
    grid, fold = opts.grid, opts.fold_tail
    loads = pool_loads(system, task_rate)
    lam, es, k = loads.llm_arrival_rate, system.llm.mean_service, system.llm.servers
    wp = wait_parameters(lam, es, system.llm.cv, k, opts.ca2)
    if wp is None:
        return {"stable": False}
    ca2_t = float(opts.tool_ca2) if isinstance(opts.tool_ca2, (int, float)) else opts.ca2
    r_t = response_pmf(loads.tool_arrival_rate, system.tool.mean_service, system.tool.cv, system.tool.servers,
                       grid, float(ca2_t))
    # mean time between two requests of a task: LLM response + tool join (pooled calibration)
    join_mean = pmf_mean(_join_pmf(r_t, system.workflow.fanout, system.workflow.fanout_kind), grid) \
        if system.workflow.fanout else 0.0
    delta = es + wp.mean_wait + join_mean
    m_w = wp.mean_wait
    var_w = 2.0 * wp.prob_wait * wp.conditional_mean ** 2 - m_w ** 2
    total, norm, diag = np.zeros(grid.n), 0.0, {}
    max_n = max(len(c.step_pmf) for c in classes)
    max_req = int(np.ceil(max_n * max(1.0 / (1.0 - c.failure_prob) for c in classes))) + 2
    acf = mmk_excess_acf(lam, 1.0 / es, k, delta * np.arange(1, max_req + 1)) if (correlate and m_w > 0) else None
    for c in classes:
        p, r = c.failure_prob, c.max_retries
        w_att = np.array([p ** i * (1.0 - p) for i in range(r + 1)])
        w_att /= w_att.sum()
        a = float((np.arange(1, r + 2) * w_att).sum())  # attempts per successful step
        s = 1.0 - p ** (r + 1)
        pi = np.asarray(c.step_pmf, float)
        w_steps = pi * s ** np.arange(1, pi.size + 1)
        ps = float(w_steps.sum())
        w_steps = w_steps / w_steps.sum()
        n_idx = np.arange(1, pi.size + 1)
        if acf is not None:
            v = np.zeros(pi.size)
            for i, n in enumerate(n_idx):
                nreq = n * a
                if nreq <= 1.0:
                    continue
                mm = np.arange(1, int(np.floor(nreq - 1e-9)) + 1)
                dn = 1.0 + 2.0 * np.sum((1.0 - mm / nreq) * acf[: mm.size])
                v[i] = max(var_w * (dn - 1.0) / ((nreq - 1.0) * m_w ** 2), 0.0)
            # group step counts with similar v into bins (by weighted quantiles of v)
            live = w_steps > 0
            order = np.argsort(v)
            cw_ = np.cumsum(w_steps[order])
            groups = np.minimum((cw_ * bins / cw_[-1] - 1e-12).astype(int), bins - 1)
            gid = np.empty(pi.size, int)
            gid[order] = groups
        else:
            v = np.zeros(pi.size)
            gid = np.zeros(pi.size, int)
            live = w_steps > 0
        cu2 = np.expm1(c.tau2) if c.tau2 > 0 else 0.0
        cw = float(np.sqrt(max((1.0 + c.cv ** 2) / (1.0 + cu2) - 1.0, 0.05 ** 2))) if c.tau2 > 0 else c.cv
        us_run, ws_run = _gh(c.tau2, run_nodes)
        out = np.zeros(grid.n)
        for g in np.unique(gid[live]):
            sel = (gid == g) & live
            wg = np.where(sel, w_steps, 0.0)
            last = np.flatnonzero(wg)[-1] + 1
            vg = float((v[sel] * w_steps[sel]).sum() / w_steps[sel].sum())
            us_w, ws_w = _gh(np.log1p(vg), nodes) if vg > 0 else (np.array([1.0]), np.array([1.0]))
            diag.setdefault("v_groups", []).append(vg)
            for uw, ww in zip(us_w, ws_w):
                wait = wait_pmf(WaitParameters(wp.prob_wait, wp.conditional_mean * uw, wp.mean_wait * uw,
                                               wp.utilization), grid)
                for ur, wr in zip(us_run, ws_run):
                    att = _attempt_pmfs(c, wait, r_t, grid, fold, ur, cw)
                    step = _mixture_of_powers(att, w_att, fold)
                    out += ww * wr * _mixture_of_powers(step, wg[:last], fold)
        total += c.share * ps * out
        norm += c.share * ps
    total /= norm
    st = summarize(total, grid)
    return {"stable": True, **{q: st[q] for q in ("mean", "p50", "p95", "p99")},
            "delta": delta, "acf_lag1": float(acf[0]) if acf is not None else 0.0,
            "v_groups": diag.get("v_groups", [])}
