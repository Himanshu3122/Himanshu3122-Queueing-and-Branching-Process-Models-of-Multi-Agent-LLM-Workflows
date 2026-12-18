"""Pointwise stationary approximation with backlog carryover under the real arrival hours.

The stationary model sees only the mean rate of an arrival hour. This predictor sees the hour's minute-by-minute
rate. For each trace minute i (an interval of length L in replay time) it computes the offered LLM utilization
u_i from the minute's task count. The minute is then served at
    rho_eff,i = min(rho_max, u_i + B_{i-1} / (k L)),
and work above rho_max is carried as a backlog (server-seconds) to the next minute,
    B_i = max(0, B_{i-1} + (u_i - rho_max) k L),
in the spirit of the stationary backlog-carryover approach of Stolletz (2008, EJOR 190(2):478-493). A request in
minute i waits, in addition to the stationary wait at rho_eff,i, the fluid backlog delay d_i = (B_{i-1} + B_i) / (2k).
Tasks arriving in minute i take the model's latency distribution at (rho_eff,i, d_i): the same model as the paper's
(empirical step law, calibrated system, ca2 = 1), with every LLM response shifted by d_i. The prediction for the hour
is the mixture of these distributions weighted by the minute's task count. One trace minute lasts
L = 60 min(n, hour size) / (3600 rate) seconds of replay time. No parameter is fitted to the replays;
rho_max is fixed at 0.95 and the results are also reported for 0.90 and 0.98.

The task rate profile is taken from the full trace hour; the replays thin the hour to n tasks at random, which keeps
the profile in expectation. A task's requests span its duration T (the model's mean latency); when T is longer than
the interval L, the request rate is the trailing average of the task rate over T.

Compared with the replays already stored in rule_arrival_error.json (real-hour replays, 3 seeds, the same rates):
  PSA arrival factor   = PSA p99 / stationary p99 - 1, against the measured arrival error (real hour / Poisson - 1)
  total error          = PSA p99 / real-hour replay p99 - 1, against the stationary model's total error.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/psa_backlog.py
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
import rule_heldout_hours as R  # noqa: E402
from rule_arrival_error import setup  # noqa: E402
from rule_other_workloads import select_all  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.grid import Grid, convolve, quantile, mean as pmf_mean  # noqa: E402
from agentq.model import _join_pmf, _mixture_of_powers, predict, tool_arrival_scv  # noqa: E402
from agentq.queueing import response_pmf  # noqa: E402
from agentq.structure import pool_loads, rate_for_llm_utilization, structural_quantities  # noqa: E402

RHO_MAX = (0.95, 0.90, 0.98)
HORIZON_FACTOR = 3  # grid points x3 so backlog delays stay inside the horizon
D_LEVELS = np.concatenate([[0.0], np.geomspace(0.25, 5000.0, 60)])


def task_pmf(system, rate, opts, delay):
    """chain_prediction with every LLM response shifted by ``delay`` seconds (same code path otherwise)."""
    wf, grid = system.workflow, opts.grid
    sq = structural_quantities(wf)
    loads = pool_loads(system, rate)
    exp = opts.service_dist == "exponential"
    cv_l, cv_t = (1.0, 1.0) if exp else (system.llm.cv, system.tool.cv)
    if opts.tool_ca2 == "batch":
        ca2_t = tool_arrival_scv(wf.fanout, wf.fanout_kind)
    elif opts.tool_ca2 is not None:
        ca2_t = float(opts.tool_ca2)
    else:
        ca2_t = opts.ca2
    assert opts.use_queueing and opts.use_fork_join and wf.step_pmf is not None
    r_l = response_pmf(loads.llm_arrival_rate, system.llm.mean_service, cv_l, system.llm.servers, grid, opts.ca2,
                       opts.service_dist)
    r_t = response_pmf(loads.tool_arrival_rate, system.tool.mean_service, cv_t, system.tool.servers, grid,
                       ca2_t, opts.service_dist)
    if r_l is None or r_t is None:
        raise RuntimeError("unstable interval: rho_eff is capped below 1, so this should not happen")
    s = int(round(delay / grid.dt))
    if s > 0:
        sh = np.zeros_like(r_l)
        if s < r_l.size:
            sh[s:] = r_l[: r_l.size - s]
            sh[-1] += r_l[r_l.size - s:].sum()
        else:
            sh[-1] = 1.0
        r_l = sh
    fold = opts.fold_tail
    attempt = r_l if wf.fanout == 0 else convolve(r_l, _join_pmf(r_t, wf.fanout, wf.fanout_kind), fold)
    p, r = wf.failure_prob, wf.max_retries
    w_att = np.array([p**i * (1.0 - p) for i in range(r + 1)])
    step = _mixture_of_powers(attempt, w_att / w_att.sum(), fold)
    pi = np.asarray(wf.step_pmf)
    w = pi * sq.step_success ** np.arange(1, pi.size + 1)
    w = w[: np.flatnonzero(w)[-1] + 1]
    return _mixture_of_powers(step, w / w.sum(), fold)


def profile(sel, n_full_rate, rate, n, T):
    """Per-trace-minute task rate (replay time) for one hour, trailing-averaged over the task duration T."""
    t = np.sort(sel - sel.min())
    # the replay keeps min(n, hour size) arrivals of the hour at random and rescales them to the mean rate,
    # so one trace second lasts min(n, len) / 3600 / rate replay seconds
    scale = (min(n, len(t)) / 3600.0) / rate  # replay seconds per trace second
    sec = np.bincount(np.minimum(t.astype(int), 3599), minlength=3600).astype(float)
    w = max(1, int(round(T / scale)))
    if w > 1:
        c = np.concatenate([[0.0], np.cumsum(sec)])
        idx = np.arange(1, 3601)
        lo = np.maximum(0, idx - w)
        req = (c[idx] - c[lo]) / (idx - lo)
    else:
        req = sec
    arrivals = sec.reshape(60, 60).sum(1)
    req_min = req.reshape(60, 60).sum(1)
    L = 60.0 * scale
    lam_req = rate * req_min / req_min.mean()  # task rate driving the pools in each minute
    weights = arrivals / arrivals.sum()
    return lam_req, weights, L, scale


def sbc(lam, rate, rho, rho_max, k, L):
    u = rho * lam / rate
    B, rho_eff, d = 0.0, [], []
    for ui in u:
        r_eff = min(rho_max, ui + B / (k * L))
        Bn = max(0.0, B + (ui - rho_max) * k * L)
        rho_eff.append(r_eff)
        d.append((B + Bn) / (2.0 * k))
        B = Bn
    return np.array(rho_eff), np.array(d), B


def run(job):
    wl, rho = job
    t0 = time.time()
    prm, system, _ = setup(wl)
    base = _options(prm)
    opts = replace(base, grid=Grid(dt=base.grid.dt, n=base.grid.n * HORIZON_FACTOR))
    rate = rate_for_llm_utilization(system, rho)
    n = prm["n_tasks"]
    k = system.llm.servers
    stored = json.loads((HERE / "out" / "rule_arrival_error.json").read_text())["results"]
    rows = [r for r in stored["rows"] if r["workload"] == wl and abs(r["rho_llm"] - rho) < 1e-9]
    pois = next(p for p in stored["poisson"] if p["workload"] == wl and abs(p["rho_llm"] - rho) < 1e-9)
    stat_pmf = task_pmf(system, rate, opts, 0.0)
    stat_p99 = quantile(stat_pmf, opts.grid, 0.99)
    T = pmf_mean(stat_pmf, opts.grid)
    hours = {(h["trace"], h["hour"]): sel for h, sel in select_all(get_params("real_azure2024"))}
    cache = {}

    def get(r_eff, d):
        key = (round(r_eff / 0.005) * 0.005, float(D_LEVELS[np.argmin(np.abs(D_LEVELS - d))]))
        if key not in cache:
            cache[key] = task_pmf(system, rate * key[0] / rho, opts, key[1])
        return cache[key]

    out = []
    for r in rows:
        sel = hours[(r["trace"], r["hour"])]
        lam, wts, L, scale = profile(sel, None, rate, n, T)
        res = {}
        for rm in RHO_MAX:
            r_eff, d, B_end = sbc(lam, rate, rho, rm, k, L)
            mix = np.zeros(opts.grid.n)
            for i in range(60):
                if wts[i] > 0:
                    mix += wts[i] * get(r_eff[i], d[i])
            p99 = quantile(mix, opts.grid, 0.99)
            res[str(rm)] = {"p99": p99, "tail_mass": float(mix[-1]), "max_rho_eff": float(r_eff.max()),
                            "max_delay_s": float(d.max()), "end_backlog": B_end,
                            "psa_factor": p99 / stat_p99 - 1.0, "total_error": p99 / r["replay_p99"][0] - 1.0}
        out.append({"trace": r["trace"], "hour": r["hour"], "x": r["x"], "fit_hour": r.get("fit_hour", False),
                    "replay_p99": r["replay_p99"], "arrival_error": r["arrival_error_p99"],
                    "stationary_total_error": r["total_error_p99"], "interval_replay_s": L,
                    "task_duration_s": T, "psa": res})
    return {"workload": wl, "rho_llm": rho, "rate": rate, "stationary_p99_grid": stat_p99,
            "model_p99_stored": pois["model_p99"], "poisson_p99": pois["poisson_p99"], "rows": out,
            "n_cached": len(cache), "seconds": time.time() - t0}


def bands(rows, key):
    out = {}
    for b, lo, hi in (("below", -1, R.THRESHOLD), ("between", R.THRESHOLD, 1.0), ("above", 1.0, 9)):
        v = [key(r) for r in rows if lo <= r["x"] < hi]
        out[b] = {"n": len(v), "within20": int(sum(abs(x) <= 0.20 for x in v)),
                  "min": min(v) if v else None, "max": max(v) if v else None,
                  "median_abs": float(np.median(np.abs(v))) if v else None}
    return out


def main():
    t0 = time.time()
    jobs = [(wl, rho) for wl in ("pooled", "kg", "swegym") for rho in (0.7, 0.8)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(run, jobs))
    from scipy import stats
    ev = {}
    for wl in ("pooled", "kg", "swegym", "all"):
        rows = [r for x in res if wl in ("all", x["workload"]) for r in x["rows"]]
        e = {"stationary_total": bands(rows, lambda r: r["stationary_total_error"]),
             "arrival_error": bands(rows, lambda r: r["arrival_error"])}
        for rm in RHO_MAX:
            s = str(rm)
            e[f"psa_total_{s}"] = bands(rows, lambda r, s=s: r["psa"][s]["total_error"])
            e[f"psa_factor_{s}"] = bands(rows, lambda r, s=s: r["psa"][s]["psa_factor"])
            a = np.log1p([r["arrival_error"] for r in rows])
            f = np.log1p([r["psa"][s]["psa_factor"] for r in rows])
            e[f"factor_vs_arrival_{s}"] = {"spearman": float(stats.spearmanr(a, f)[0]),
                                           "median_log_ratio": float(np.median(f - a)),
                                           "within_factor_1.5": int(np.sum(np.abs(f - a) <= np.log(1.5))), "n": len(a)}
        ev[wl] = e
    save(HERE / "out", "psa_backlog", {"results": res, "evaluation": ev},
         {"rho_max": RHO_MAX, "horizon_factor": HORIZON_FACTOR, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/psa_backlog.py")
    print(json.dumps(ev, indent=1))


if __name__ == "__main__":
    main()
