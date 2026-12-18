"""Load-dependent LLM service for a batching engine, calibrated from the closed-loop ramp only.

The engine is represented as one flow-equivalent server (Chandy, Herzog and Woo, 1975) with
processor sharing: with n requests in the engine, each request advances at 1/f(n) of its
single-request speed, where the slowdown f(n) is measured in the calibration ramp as
    f(n) = mean measured latency / mean single-request service time (fitted from calib_single)
over the requests of ramp level n (n = 1, 2, 4, ..., 256), interpolated in log n and held
constant beyond 256. The number of requests in the engine is the birth-death process with
arrival rate lambda_L and departure rate n / (f(n) E[S]) in state n (insensitive for PS), so
    pi(n) ~ prod_{i<=n} lambda_L E[S] f(i) / i.
Two response approximations for a request with single-request service time S (same mean and CV
as in the fixed pool):
  frozen: a request that finds n others takes S f(n+1) (the pi-mixture of scaled service pmfs);
  little: T = S E[T]/E[S] with E[T] = E[N]/lambda_L (Little's law), the processor-sharing result
          that the conditional mean response is proportional to S; designed after the frozen
          variant overestimated p99, because the number in service changes during a request. This replaces the LLM response pmf in the model's task
composition (agentq.model.chain_prediction); everything else is unchanged.

No sweep data are used for calibration. Run (from revision_experiments/_repo):
    .venv/Scripts/python.exe ../GPU/gpu_loaddep.py      -> GPU/out/gpu_loaddep.json
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "EXT"))
from common_rev import params as get_params  # noqa: E402

import agentq.model as M  # noqa: E402
from agentq.datasets.service import TokenLatencyModel  # noqa: E402
from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _workloads, calibrated_system  # noqa: E402
from agentq.queueing import service_pmf  # noqa: E402

RES = HERE / "extracted" / "results"
LEVELS = (30, 60, 80, 90)
NMAX = 4000


def slowdown_curve(lat: TokenLatencyModel):
    rows = list(csv.DictReader((RES / "calib_ramp.csv").open()))
    by = {}
    for r in rows:
        if r["ok"] != "True":
            continue
        n = int(r["task"])  # gpu_replay.py stores the ramp concurrency in the task column
        by.setdefault(n, [[], []])
        by[n][0].append(float(r["t_done"]) - float(r["t_send"]))
        by[n][1].append(lat.service_time(int(r["ctx"]), int(r["out"])))
    ns = np.array(sorted(by))
    f = np.array([np.mean(by[n][0]) / np.mean(by[n][1]) for n in ns])
    return ns, f


def f_of(n, ns, f):
    x = np.log(np.clip(n, ns[0], ns[-1]))
    return np.interp(x, np.log(ns), f)


def occupancy(lam, es, ns, f):
    n = np.arange(1, NMAX + 1)
    logr = np.log(lam * es) + np.log(f_of(n, ns, f)) - np.log(n)
    logp = np.concatenate([[0.0], np.cumsum(logr)])
    if logr[-1] >= 0:  # not stable: occupancy does not decay
        return None
    p = np.exp(logp - logp.max())
    return p / p.sum()


def ld_response_pmf(lam, es, cv, grid, dist, ns, f, variant):
    pi = occupancy(lam, es, ns, f)
    if pi is None:
        return None, None
    en = float(np.dot(np.arange(NMAX + 1), pi))
    if variant == "little":  # PS conditional mean: T = S * E[T]/E[S], with E[T] = E[N]/lambda (Little)
        return service_pmf(es * en / (lam * es), cv, grid, dist), en
    fac = f_of(np.arange(1, NMAX + 2), ns, f)  # f(n+1) for n = 0..NMAX
    out = np.zeros(grid.n)
    mass = 0.0
    for n in np.argsort(pi)[::-1]:
        if mass > 1 - 1e-6:
            break
        out += pi[n] * service_pmf(es * fac[n], cv, grid, dist)
        mass += pi[n]
    return out / out.sum(), en


def measured_occupancy(level):
    """Time-average number of LLM requests in the engine between 60 s and the last task arrival."""
    rows = list(csv.DictReader((RES / f"sweep_rho{level}_rep0.csv").open()))
    t_end = max(float(r["t_send"]) for r in rows if r["kind"] == "task")
    lo, hi = 60.0, t_end
    busy = sum(max(0.0, min(float(r["t_done"]), hi) - max(float(r["t_send"]), lo))
               for r in rows if r["kind"] == "llm")
    n_req = sum(lo <= float(r["t_send"]) < hi for r in rows if r["kind"] == "llm")
    return busy / (hi - lo), n_req / (hi - lo)


def main():
    ga = json.loads((HERE / "out" / "gpu_analysis.json").read_text())
    lf = ga["latency_fit"]
    lat = TokenLatencyModel(overhead_s=max(lf["overhead_s"], 0.0), prefill_ms_per_token=lf["prefill_ms_per_token"],
                            decode_ms_per_token=lf["decode_ms_per_token"])
    ns, f = slowdown_curve(lat)
    f = np.maximum.accumulate(f)  # slowdown is non-decreasing in n
    print("slowdown f(n):", dict(zip(ns.tolist(), np.round(f, 2).tolist())))
    prm = get_params("real_validation_empirical")
    prm["envs"] = ["mixed"]
    trajs = _workloads(prm)["mixed"]
    opts = _options(prm)
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical", "llm_servers": 10_000}, "mixed")[0]
    es, cv = system.llm.mean_service, system.llm.cv
    orig = M.response_pmf
    state = {}

    def patched(lam, mean, cv_, k, grid, ca2, dist):
        if k == 10_000:  # the LLM pool: replace by the load-dependent server
            pmf, en = ld_response_pmf(lam, mean, cv_, grid, dist, ns, f, state["variant"])
            state["en"] = en
            return pmf
        return orig(lam, mean, cv_, k, grid, ca2, dist)

    M.response_pmf = patched
    res = {"method": "flow-equivalent server, processor sharing, slowdown from calib_ramp only",
           "slowdown": {"n": ns.tolist(), "f": f.tolist()}, "mean_service_s": es, "cv_service": cv, "levels": []}
    meas = {r["level"]: r["measured"] for r in ga["levels"] if r["k_L"] == ga["k_main"]}
    for variant in ("frozen", "little"):
      state["variant"] = variant
      for lv in LEVELS:
        rate = lv / 100 * ga["sat_task_rate"]
        p = M.predict(system, rate, opts)
        m = meas[lv]
        row = {"variant": variant, "level": lv, "task_rate": rate, "mean_in_engine": state.get("en"),
               "p50": p.p50, "p99": p.p99, "err_p50": p.p50 / m["p50"] - 1, "err_p99": p.p99 / m["p99"] - 1,
               "measured": {"p50": m["p50"], "p99": m["p99"]}}
        res["levels"].append(row)
        print(f"{variant} {lv}%: E[N]={row['mean_in_engine']:.1f}  p50 {p.p50:.1f} vs {m['p50']:.1f} ({100 * row['err_p50']:+.0f}%)"
              f"  p99 {p.p99:.1f} vs {m['p99']:.1f} ({100 * row['err_p99']:+.0f}%)", flush=True)
    # ---- class variant: one service class per environment (Section ext), engine shared by all
    # The slowdown factor phi = E[N]/(lambda_L E[S]) and the tool-pool load come from the pooled
    # workload; each class keeps its own step law, failure law, service mean and CV.
    from agentq.grid import summarize
    from agentq.structure import pool_loads
    envs = sorted({t.env for t in trajs})
    # tool servers set to a sentinel so that the class system's own (partial) load does not trip the
    # stability check; the patched response uses the real 16 workers at the pooled tool load
    k_tool = prm["tool"]["servers"]
    csys = {e: calibrated_system([t for t in trajs if t.env == e], lat,
                                 {**prm, "step_law": "empirical", "llm_servers": 10_000,
                                  "tool": {**prm["tool"], "servers": 10_001}}, e)[0] for e in envs}
    w = {e: sum(t.env == e for t in trajs) / len(trajs) for e in envs}

    def patched_cls(lam, mean, cv_, k, grid, ca2, dist):
        if k == 10_000:
            return service_pmf(mean * state["phi"], cv_, grid, dist)
        return orig(state["lam_tool"], mean, cv_, k_tool if k == 10_001 else k, grid, ca2, dist)

    M.response_pmf = patched_cls
    for lv in LEVELS:
        rate = lv / 100 * ga["sat_task_rate"]
        loads = pool_loads(system, rate)
        lam = loads.llm_arrival_rate
        pi = occupancy(lam, es, ns, f)
        en = float(np.dot(np.arange(NMAX + 1), pi))
        state.update(phi=en / (lam * es), lam_tool=loads.tool_arrival_rate)
        pmf = sum(w[e] * M.predict(csys[e], rate, opts).pmf for e in envs)
        st = summarize(pmf / pmf.sum(), opts.grid)
        m = meas[lv]
        row = {"variant": "little+class", "level": lv, "task_rate": rate, "mean_in_engine": en, "phi": state["phi"],
               "p50": st["p50"], "p99": st["p99"], "err_p50": st["p50"] / m["p50"] - 1, "err_p99": st["p99"] / m["p99"] - 1,
               "measured": {"p50": m["p50"], "p99": m["p99"]}}
        row["measured_in_engine"], row["measured_llm_rate"] = measured_occupancy(lv)
        row["model_llm_rate"] = lam
        res["levels"].append(row)
        print(f"little+class {lv}%: phi={state['phi']:.2f}  p50 {st['p50']:.1f} vs {m['p50']:.1f} ({100 * row['err_p50']:+.0f}%)"
              f"  p99 {st['p99']:.1f} vs {m['p99']:.1f} ({100 * row['err_p99']:+.0f}%)", flush=True)
    M.response_pmf = orig
    (HERE / "out" / "gpu_loaddep.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
