"""Can the arrival variability c_a^2 that Eq. (1) needs be estimated from the calibration data alone?

Sec. 6.8 measures, on the replays, the c_a^2 that makes Eq. (1) reproduce the replayed mean wait (1.31 to 1.82).
Here we estimate it without the replay. A zero-load request stream is built from the calibration trajectories:
Poisson task arrivals at the model's rate; each task issues its recorded LLM requests in sequence, separated by
its recorded LLM service times and a tool join drawn from the tool pool's service law (no waiting anywhere).
The index of dispersion of request counts of this stream, IDC(t), is evaluated at two time scales fixed in advance:
  delta   the model's mean time between two requests of a task (as in congestion.py)
  tau     the integral correlation time of the M/M/k excess queue, int_0^inf r(t) dt (from congestion.mmk_excess_acf)
Each candidate is compared with the needed c_a^2 of wait_diagnosis.json (AgentInstruct; measured on replays) and
then used in the model with the congestion correction.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/ca2_estimate.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.grid import mean as pmf_mean  # noqa: E402
from agentq.model import _join_pmf  # noqa: E402
from agentq.queueing import lognormal_params, response_pmf, wait_parameters  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import pool_loads, rate_for_llm_utilization  # noqa: E402

RHOS = (0.5, 0.8, 0.9)
N_TASKS = 19_366
SEEDS = 4


def excess_corr_time(lam, mu, k):
    """Integral correlation time of (Q - k)^+ for M/M/k: sum_j c_j / |w_j| / var."""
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
    c2 = ((np.sqrt(pi) * g) @ v) ** 2
    live = w < -1e-12
    return float((c2[live] / -w[live]).sum() / var)


def zero_load_stream(tasks, rate, tool, n, seed):
    rng = np.random.default_rng(seed)
    arr = poisson_arrivals(rng, rate, n)
    idx = rng.integers(0, len(tasks), arr.size)
    mu_t, sg_t = lognormal_params(tool.mean_service, tool.cv)
    times = []
    for a, i in zip(arr, idx):
        t = float(a)
        for svc, k in tasks[i][0]:
            times.append(t)
            t += svc + (float(rng.lognormal(mu_t, sg_t, k).max()) if k > 0 else 0.0)
    return np.sort(np.array(times))


def idc(t, width):
    t = t[(t >= t[0] + 0.1 * (t[-1] - t[0]))]
    nb = int((t[-1] - t[0]) // width)
    if nb < 30:
        return None
    c = np.bincount(((t - t[0]) // width).astype(int), minlength=nb)[:nb]
    return float(c.var(ddof=1) / c.mean())


def job(env):
    if env.startswith("swegym"):
        prm = get_params("real_validation_swegym_empirical")
        name = env.split("/")[1]
    else:
        prm = get_params("real_validation_empirical")
        name = env
    prm = {**prm, "envs": [name], "step_law": "empirical"}
    lat, opts = _latency(prm), _options(prm)
    trajs = _workloads(prm)[name]
    system = calibrated_system(trajs, lat, prm, name)[0]
    tasks = _replay_tasks(trajs, lat)
    es, k = system.llm.mean_service, system.llm.servers
    rows = []
    for rho in RHOS:
        rate = rate_for_llm_utilization(system, rho)
        loads = pool_loads(system, rate)
        wp = wait_parameters(loads.llm_arrival_rate, es, system.llm.cv, k, 1.0)
        r_t = response_pmf(loads.tool_arrival_rate, system.tool.mean_service, system.tool.cv, system.tool.servers,
                           opts.grid, 1.0)
        join = pmf_mean(_join_pmf(r_t, system.workflow.fanout, system.workflow.fanout_kind), opts.grid) \
            if system.workflow.fanout else 0.0
        delta = es + wp.mean_wait + join
        tau = excess_corr_time(loads.llm_arrival_rate, 1.0 / es, k)
        est = {"delta": [], "tau": []}
        for seed in range(SEEDS):
            st = zero_load_stream(tasks, rate, system.tool, N_TASKS, 20_000 + seed)
            for key, w in (("delta", delta), ("tau", tau)):
                v = idc(st, w)
                if v is not None:
                    est[key].append(v)
        rows.append({"rho_llm": rho, "rate": rate, "delta_s": delta, "tau_s": tau, "mean_service_s": es,
                     "ca2_delta": float(np.mean(est["delta"])), "ca2_tau": float(np.mean(est["tau"]))})
        print(env, rho, {k_: round(v, 3) for k_, v in rows[-1].items()}, flush=True)
    return env, rows


def main():
    t0 = time.time()
    envs = ["os", "db", "alfworld", "webshop", "kg", "mixed", "swegym/gpt-4o", "swegym/claude", "swegym/all"]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = dict(ex.map(job, envs))
    wd = json.loads((HERE / "out" / "wait_diagnosis.json").read_text())["results"]
    cmp = {}
    for env in ("os", "db", "alfworld", "webshop", "kg", "mixed"):
        need = {r["rho_llm"]: r["ca2_needed"] for r in wd[env]}
        cmp[env] = [{"rho_llm": r["rho_llm"], "needed": need[r["rho_llm"]], "delta": r["ca2_delta"], "tau": r["ca2_tau"]}
                    for r in res[env]]
    save(HERE / "out", "ca2_estimate", {"estimates": res, "compare_needed": cmp}, {"design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/ca2_estimate.py")
    print(json.dumps(cmp, indent=1))


if __name__ == "__main__":
    main()
