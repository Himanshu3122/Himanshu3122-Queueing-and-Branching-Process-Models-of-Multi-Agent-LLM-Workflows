"""Does the planning rule screen the error that real arrivals add, separately from a workload's own bias?

The rule's p99 errors (Sec. 6.7) are total errors: model against the replay driven by a real arrival hour.
They include the workload's own bias under Poisson arrivals (+15% to +26% for the pooled workload, about
-20% for KG and SWE-Gym at rho_L 0.7-0.8). This script computes, for the pooled AgentInstruct workload, KG
and SWE-Gym (empirical step law), the Poisson replay at the same rate, seeds and task count (reference 2),
and splits each point's error into
  arrival error = replayed p99 under the real hour / replayed p99 under Poisson arrivals - 1  (ref. 3 vs ref. 2)
  total error   = model p99 / replayed p99 under the real hour - 1.
Pooled: the 35 hours (14 fit + 21 held-out) are replayed here with the empirical step law
(params real_azure2024_empirical, as R2-06). KG and SWE-Gym: real-hour replays from rule_other_workloads.json.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/rule_arrival_error.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "R2-06"))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402
import rule_heldout_hours as R  # noqa: E402
from rule_other_workloads import select_all  # noqa: E402

from agentq.datasets.azure import rescale_arrivals  # noqa: E402
from agentq.experiments.common import relative_error  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.experiments.real_azure2024 import _hour_arrivals  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

TOL = 0.20


def setup(wl):
    if wl == "pooled":
        prm = get_params("real_azure2024_empirical")
        trajs = _workloads({**prm, "envs": [prm["workload"]]})[prm["workload"]]
        name = prm["workload"]
    elif wl == "kg":
        prm = get_params("real_validation_empirical")
        prm.update({"envs": ["kg"], "n_tasks": 12031, "seeds": 3})
        trajs, name = _workloads(prm)["kg"], "kg"
    else:
        prm = get_params("real_validation_swegym_empirical")
        prm["envs"] = ["all"]
        trajs, name = _workloads(prm)["all"], "swegym"
    lat = _latency(prm)
    system, _ = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, name)
    return prm, system, _replay_tasks(trajs, lat)


def run(job):
    wl, rho, hours = job
    prm, system, tasks = setup(wl)
    n = prm["n_tasks"]
    rate = rate_for_llm_utilization(system, rho)
    model = _pred_dict(system, rate, _options(prm))
    pois = _replay(tasks, lambda s, rng: poisson_arrivals(rng, rate, n), system, prm)
    rows = []
    for h, sel in hours or []:
        t = sel + 0.0
        ref = _replay(tasks, lambda s, rng, t=t, hour=h["hour"]: rescale_arrivals(_hour_arrivals(t, hour, n, rng), rate),
                      system, prm)
        rows.append({**h, "workload": wl, "rho_llm": rho, "x": rho * h["peak_ratio_1min"], "replay_p99": ref["p99"],
                     "model_p99": model["p99"], "error": {q: relative_error(model.get(q), ref[q][0]) for q in ("mean", "p99")}})
    return {"workload": wl, "rho_llm": rho, "rate": rate, "n_tasks": n, "seeds": prm["seeds"], "poisson_p99": pois["p99"],
            "model_p99": model["p99"], "poisson_error_p99": relative_error(model["p99"], pois["p99"][0]), "rows": rows}


def bands(rows, key):
    out = {}
    for b, lo, hi in (("below", -1, R.THRESHOLD), ("between", R.THRESHOLD, 1.0), ("above", 1.0, 9)):
        v = [r[key] for r in rows if lo <= r["x"] < hi]
        out[b] = {"n": len(v), "within_tol": int(sum(abs(x) <= TOL for x in v)), "under": int(sum(x < 0 for x in v)),
                  "min": min(v) if v else None, "max": max(v) if v else None}
    return out


def main() -> None:
    t0 = time.time()
    hours = select_all(get_params("real_azure2024"))
    jobs = [("pooled", rho, hours) for rho in (0.7, 0.8)] + [(wl, rho, None) for wl in ("kg", "swegym") for rho in (0.7, 0.8)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(run, jobs))
    other = json.loads((HERE / "out" / "rule_other_workloads.json").read_text())["results"]["rows"]
    pois = {(r["workload"], r["rho_llm"]): r for r in res}
    rows = [r for x in res for r in x["rows"]] + other
    for r in rows:
        p = pois[(r["workload"], r["rho_llm"])]
        r["arrival_error_p99"] = r["replay_p99"][0] / p["poisson_p99"][0] - 1.0
        r["total_error_p99"] = r["error"]["p99"]
    ev = {wl: {"total": bands([r for r in rows if r["workload"] == wl], "total_error_p99"),
               "arrival": bands([r for r in rows if r["workload"] == wl], "arrival_error_p99"),
               "poisson_error_p99": {str(rho): pois[(wl, rho)]["poisson_error_p99"] for rho in (0.7, 0.8)}}
          for wl in ("pooled", "kg", "swegym")}
    ev["all"] = {"arrival": bands(rows, "arrival_error_p99")}
    from scipy import stats
    for wl in ("pooled", "kg", "swegym"):
        sub = [r for r in rows if r["workload"] == wl]
        ev[wl]["spearman_arrival"] = float(stats.spearmanr([r["x"] for r in sub], [r["arrival_error_p99"] for r in sub])[0])
    save(HERE / "out", "rule_arrival_error", {"poisson": [{k: v for k, v in x.items() if k != "rows"} for x in res],
                                              "rows": rows, "evaluation": ev},
         {"threshold": R.THRESHOLD, "tolerance": TOL, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/rule_arrival_error.py")
    print(json.dumps(ev, indent=1))


if __name__ == "__main__":
    main()
