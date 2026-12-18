"""Backlog carryover for sequential requests: the backlog delays a task once, not at every request.

psa_backlog.py (AU-08) adds the fluid backlog delay d_i = (B_{i-1} + B_i) / (2k) to every LLM request of a task,
as for an open stream of independent requests. A task issues its requests one after another, so while a backlog
B exists its later requests are themselves held back, and the pool, working at full speed, clears the work ahead
of the task in about B / k seconds (Little's law for the work in the system). This variant therefore shifts the
latency of a task arriving in minute i once by d_i, and otherwise uses the same intervals, the same carryover
B_i = max(0, B_{i-1} + (u_i - rho_max) k L), the same stationary model at rho_eff,i and the same rho_max values
(0.95 main; 0.90 and 0.98). It was designed after psa_backlog.py had been seen to overestimate in overloaded
hours; no parameter is fitted to the replays.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/psa_closed.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "R2-06"))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402
import psa_backlog as P  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.grid import Grid, quantile, mean as pmf_mean  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402


def shift(pmf, d, dt):
    s = int(round(d / dt))
    if s <= 0:
        return pmf
    out = np.zeros_like(pmf)
    if s < pmf.size:
        out[s:] = pmf[: pmf.size - s]
        out[-1] += pmf[pmf.size - s:].sum()
    else:
        out[-1] = 1.0
    return out


def run(job):
    wl, rho = job
    t0 = time.time()
    prm, system, _ = P.setup(wl)
    base = _options(prm)
    opts = replace(base, grid=Grid(dt=base.grid.dt, n=base.grid.n * P.HORIZON_FACTOR))
    rate = rate_for_llm_utilization(system, rho)
    n, k = prm["n_tasks"], system.llm.servers
    stored = json.loads((HERE / "out" / "rule_arrival_error.json").read_text())["results"]
    rows = [r for r in stored["rows"] if r["workload"] == wl and abs(r["rho_llm"] - rho) < 1e-9]
    stat_pmf = P.task_pmf(system, rate, opts, 0.0)
    stat_p99 = quantile(stat_pmf, opts.grid, 0.99)
    T = pmf_mean(stat_pmf, opts.grid)
    hours = {(h["trace"], h["hour"]): sel for h, sel in P.select_all(get_params("real_azure2024"))}
    cache = {}

    def get(r_eff):
        key = round(r_eff / 0.005) * 0.005
        if key not in cache:
            cache[key] = P.task_pmf(system, rate * key / rho, opts, 0.0)
        return cache[key]

    out = []
    for r in rows:
        lam, wts, L, _ = P.profile(hours[(r["trace"], r["hour"])], None, rate, n, T)
        res = {}
        for rm in P.RHO_MAX:
            r_eff, d, _ = P.sbc(lam, rate, rho, rm, k, L)
            mix = np.zeros(opts.grid.n)
            for i in range(60):
                if wts[i] > 0:
                    mix += wts[i] * shift(get(r_eff[i]), d[i], opts.grid.dt)
            p99 = quantile(mix, opts.grid, 0.99)
            res[str(rm)] = {"p99": p99, "psa_factor": p99 / stat_p99 - 1.0, "total_error": p99 / r["replay_p99"][0] - 1.0,
                            "tail_mass": float(mix[-1])}
        out.append({"trace": r["trace"], "hour": r["hour"], "x": r["x"], "replay_p99": r["replay_p99"],
                    "arrival_error": r["arrival_error_p99"], "stationary_total_error": r["total_error_p99"], "psa": res})
    return {"workload": wl, "rho_llm": rho, "rows": out, "n_cached": len(cache), "seconds": time.time() - t0}


def main():
    t0 = time.time()
    jobs = [(wl, rho) for wl in ("pooled", "kg", "swegym") for rho in (0.7, 0.8)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(run, jobs))
    from scipy import stats
    ev = {}
    for wl in ("pooled", "kg", "swegym", "all"):
        rows = [r for x in res if wl in ("all", x["workload"]) for r in x["rows"]]
        e = {"stationary_total": P.bands(rows, lambda r: r["stationary_total_error"])}
        for rm in P.RHO_MAX:
            s = str(rm)
            e[f"closed_total_{s}"] = P.bands(rows, lambda r, s=s: r["psa"][s]["total_error"])
            e[f"closed_factor_{s}"] = P.bands(rows, lambda r, s=s: r["psa"][s]["psa_factor"])
            a = np.log1p([r["arrival_error"] for r in rows])
            f = np.log1p([r["psa"][s]["psa_factor"] for r in rows])
            e[f"factor_vs_arrival_{s}"] = {"spearman": float(stats.spearmanr(a, f)[0]),
                                           "median_log_ratio": float(np.median(f - a)), "n": len(a)}
        ev[wl] = e
    save(HERE / "out", "psa_closed", {"results": res, "evaluation": ev}, {"rho_max": P.RHO_MAX, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/psa_closed.py")
    print(json.dumps(ev["all"], indent=1))


if __name__ == "__main__":
    main()
