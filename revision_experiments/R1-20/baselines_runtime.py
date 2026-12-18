"""R1-20 / R3-01: simple baselines and runtime.

Against the STORED replay references of real_validation_empirical.json (AgentInstruct, Poisson arrivals;
no new replay is run for the accuracy part), compare the p99 of:
  * the corrected model (empirical step law, lognormal service; as in the paper),
  * an exponential-service variant of the same model (ModelOptions(service_dist="exponential"): M/M/k pools),
  * the same model without queueing (zero-load composition), and
  * the authors' mean-value baseline (mean latency only; agentq.model.mean_value_baseline) for the mean.
Runtime: wall-clock time of one model prediction versus one replay simulation (4 seeds of 19,366 tasks)
and one simulation under the model's own assumptions, on this machine, for the pooled workload at rho_L=0.8.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R1-20/baselines_runtime.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import REPO, params as get_params, save  # noqa: E402

from agentq.experiments.common import relative_error  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.model import mean_value_baseline  # noqa: E402
from agentq.sim import poisson_arrivals, simulate_chain  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

PRM = get_params("real_validation_empirical")


def main():
    t0 = time.time()
    stored = json.loads((REPO / "results/real/full/real_validation_empirical.json").read_text())["results"]["environments"]
    lat = _latency(PRM)
    wl = _workloads(PRM)
    out = {"accuracy": {}, "runtime": {}}
    for env, v in stored.items():
        system, _ = calibrated_system(wl[env], lat, PRM, env)
        rows = []
        for r in v["rows"]:
            rate, ref = r["rate"], r["references"]["replay_poisson"]
            m = _pred_dict(system, rate, _options(PRM))
            mexp = _pred_dict(system, rate, _options(PRM, service_dist="exponential"))
            mnq = _pred_dict(system, rate, _options(PRM, use_queueing=False))
            mv = mean_value_baseline(system, rate)
            rows.append({
                "rho_llm": r["rho_llm"],
                "check_same_as_stored_p99": m["p99"] - r["model"]["p99"],
                "p99_error": {"model": relative_error(m["p99"], ref["p99"][0]),
                              "exponential_service": relative_error(mexp["p99"], ref["p99"][0]),
                              "no_queueing": relative_error(mnq["p99"], ref["p99"][0])},
                "mean_error": {"model": relative_error(m["mean"], ref["mean"][0]),
                               "exponential_service": relative_error(mexp["mean"], ref["mean"][0]),
                               "mean_value_baseline": relative_error(mv, ref["mean"][0])},
            })
        out["accuracy"][env] = rows
        print(env, [(x["rho_llm"], {k: round(100 * e) for k, e in x["p99_error"].items()}) for x in rows], flush=True)
    # runtime
    env, rho = "mixed", 0.8
    system, _ = calibrated_system(wl[env], lat, PRM, env)
    rate = rate_for_llm_utilization(system, rho)
    tasks = _replay_tasks(wl[env], lat)
    t = time.perf_counter()
    for _ in range(5):
        _pred_dict(system, rate, _options(PRM))
    out["runtime"]["model_prediction_s"] = (time.perf_counter() - t) / 5
    t = time.perf_counter()
    _replay(tasks, lambda s, r: poisson_arrivals(r, rate, PRM["n_tasks"]), system, PRM)
    out["runtime"]["replay_4seeds_s"] = time.perf_counter() - t
    t = time.perf_counter()
    for s in range(PRM["seeds"]):
        simulate_chain(system, rate, PRM["n_tasks"], seed=s)
    out["runtime"]["model_assumption_sim_4seeds_s"] = time.perf_counter() - t
    print(out["runtime"])
    save(Path(__file__).parent / "out", "baselines_runtime", out, PRM, t0, ".venv/Scripts/python.exe ../R1-20/baselines_runtime.py")


if __name__ == "__main__":
    main()
