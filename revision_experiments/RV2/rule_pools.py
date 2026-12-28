"""Round-2 (R3-09): the screening rule with a larger LLM pool.

Same 35 arrival hours and replay mechanics as ../EXT/rule_other_workloads.py (14 Azure 2024 hours used to fit the
rule, 14 further Azure 2024 hours and 7 BurstGPT part 3 hours of R2-06), but with k_L = 32 and k_T = 64 instead of
8 and 16. Workloads: the pooled AgentInstruct workload (the rule's own workload) and KG, corrected model (empirical
step law), rho_L in {0.7, 0.8}, 3 seeds of 12,031 tasks. For each point the arrival error is the replayed p99 under
the real hour against the replayed p99 under Poisson arrivals at the same rate (same seeds), as in the paper.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../RV2/rule_pools.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "EXT"))
sys.path.insert(0, str(HERE.parent / "R2-06"))
from common_rev import params as get_params, save  # noqa: E402
from rule_other_workloads import select_all  # noqa: E402

from agentq.datasets.azure import rescale_arrivals  # noqa: E402
from agentq.experiments.common import relative_error  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.experiments.real_azure2024 import _hour_arrivals  # noqa: E402
from agentq.sim.arrivals import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

KL = 32


def run(job):
    wl, rho, hours = job
    prm = get_params("real_validation_empirical")
    prm.update({"envs": [wl], "n_tasks": 12031, "seeds": 3})
    trajs = _workloads(prm)[wl]
    lat = _latency(prm)
    system, _ = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, wl)
    system = system.with_updates(**{"llm.servers": KL, "tool.servers": 2 * KL})
    tasks = _replay_tasks(trajs, lat)
    n = prm["n_tasks"]
    rate = rate_for_llm_utilization(system, rho)
    model = _pred_dict(system, rate, _options(prm))
    pois = _replay(tasks, lambda s, rng: poisson_arrivals(rng, rate, n), system, prm)
    rows = []
    for h, sel in hours:
        t = sel + 0.0
        ref = _replay(tasks, lambda s, rng, t=t, hour=h["hour"]: rescale_arrivals(_hour_arrivals(t, hour, n, rng), rate), system, prm)
        rows.append({**h, "workload": wl, "rho_llm": rho, "x": rho * h["peak_ratio_1min"],
                     "replay_p99": ref["p99"], "poisson_p99": pois["p99"], "model_p99": model["p99"],
                     "arrival_error": ref["p99"][0] / pois["p99"][0] - 1.0,
                     "error": {q: relative_error(model.get(q), ref[q][0]) for q in ("mean", "p99")}})
        print(wl, rho, h["trace"], h["hour"], round(rows[-1]["x"], 3), round(100 * rows[-1]["arrival_error"]), flush=True)
    return rows


def evaluate(rows):
    lo = [r for r in rows if r["x"] < 0.95]
    hi = [r for r in rows if r["x"] >= 1.0]
    mid = [r for r in rows if 0.95 <= r["x"] < 1.0]
    return {"n_below": len(lo), "below_within20": sum(abs(r["arrival_error"]) <= 0.2 for r in lo),
            "below_range": [min((r["arrival_error"] for r in lo), default=None), max((r["arrival_error"] for r in lo), default=None)],
            "n_between": len(mid), "between_range": [min((r["arrival_error"] for r in mid), default=None), max((r["arrival_error"] for r in mid), default=None)],
            "n_above": len(hi), "above_raised": sum(r["arrival_error"] > 0 for r in hi),
            "above_range": [min((r["arrival_error"] for r in hi), default=None), max((r["arrival_error"] for r in hi), default=None)]}


def main() -> None:
    t0 = time.time()
    hours = select_all(get_params("real_azure2024"))
    jobs = [(wl, rho, hours) for wl in ("mixed", "kg") for rho in (0.7, 0.8)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = [r for part in ex.map(run, jobs) for r in part]
    res = {"k_llm": KL, "rows": rows, "evaluation": {wl: evaluate([r for r in rows if r["workload"] == wl]) for wl in ("mixed", "kg")}}
    save(HERE / "out", "rule_pools", res, {"design": __doc__}, t0, ".venv/Scripts/python.exe ../RV2/rule_pools.py")
    import json
    print(json.dumps(res["evaluation"], indent=1))


if __name__ == "__main__":
    main()
