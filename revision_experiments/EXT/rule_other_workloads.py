"""Planning rule on two further workloads (corrected model, empirical step law).

The rule (Sec. 6.7) was fitted and tested on the pooled AgentInstruct workload. Here the same 35 arrival hours
(the 14 Azure 2024 hours used to fit the rule and the 21 hours of R2-06: 14 Azure 2024, 7 BurstGPT part 3) drive
replays of two other workloads, with the threshold fixed at 0.95:
  kg      AgentInstruct knowledge-graph tasks (single environment), 12,031 tasks, 3 seeds
  swegym  all SWE-Gym runs (GPT-4o and Claude), 12,031 tasks, 3 seeds, latency of resolved runs
at rho_L in {0.7, 0.8}; arrival thinning and rescaling as in R2-06/rule_heldout_hours.py.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/rule_other_workloads.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "R2-06"))
from common_rev import params as get_params, save  # noqa: E402
import rule_heldout_hours as R  # noqa: E402

from agentq.datasets.azure import rescale_arrivals  # noqa: E402
from agentq.experiments.common import relative_error  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.experiments.real_azure2024 import _hour_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402
from agentq.datasets.azure2024 import hourly_surge_index  # noqa: E402


def select_all(prm):
    n, orig, out = prm["n_tasks"], R.original_hours(), []
    for name, t in R.traces(prm).items():
        picks = R.pick_hours(name, t, n, orig)
        if name.startswith("azure2024_"):
            svc = name.replace("azure2024_", "")
            idx = hourly_surge_index(t)
            for h in sorted(hh for s, hh in orig if s == svc):
                k = int(np.flatnonzero(idx["hour"] == h)[0])
                picks.append({"trace": name, "hour": h, "peak_ratio_1min": float(idx["peak_ratio"][k]),
                              "surge_share_1min": float(idx["share_above"][k]), "fit_hour": True})
        for h in picks:
            out.append((h, t[(t >= h["hour"] * 3600.0) & (t < (h["hour"] + 1) * 3600.0)].copy()))
        del t
    return out


def run(job):
    wl, rho, hours = job
    if wl == "kg":
        prm = get_params("real_validation_empirical")
        prm.update({"envs": ["kg"], "n_tasks": 12031, "seeds": 3})
        trajs = _workloads(prm)["kg"]
    else:
        prm = get_params("real_validation_swegym_empirical")
        prm["envs"] = ["all"]
        trajs = _workloads(prm)["all"]
    lat = _latency(prm)
    system, _ = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, wl)
    tasks = _replay_tasks(trajs, lat)
    n = prm["n_tasks"]
    rate = rate_for_llm_utilization(system, rho)
    model = _pred_dict(system, rate, _options(prm))
    rows = []
    for h, sel in hours:
        t = sel + 0.0
        ref = _replay(tasks, lambda s, rng, t=t, hour=h["hour"]: rescale_arrivals(_hour_arrivals(t, hour, n, rng), rate), system, prm)
        rows.append({**h, "workload": wl, "rho_llm": rho, "x": rho * h["peak_ratio_1min"],
                     "replay_p99": ref["p99"], "model_p99": model["p99"],
                     "error": {q: relative_error(model.get(q), ref[q][0]) for q in ("mean", "p99")}})
    return rows


def main() -> None:
    t0 = time.time()
    hours = select_all(get_params("real_azure2024"))
    jobs = [(wl, rho, hours) for wl in ("kg", "swegym") for rho in (0.7, 0.8)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = [r for part in ex.map(run, jobs) for r in part]
    res = {"rows": rows, "evaluation": {wl: R.evaluate([r for r in rows if r["workload"] == wl]) for wl in ("kg", "swegym")}}
    save(HERE / "out", "rule_other_workloads", res, {"threshold": R.THRESHOLD, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/rule_other_workloads.py")
    import json
    print(json.dumps(res["evaluation"], indent=1))


if __name__ == "__main__":
    main()
