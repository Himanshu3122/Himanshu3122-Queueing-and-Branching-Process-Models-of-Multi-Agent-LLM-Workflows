"""R3-08, follow-up: SWE-Gym with service times drawn from the pooled distribution ACROSS runs.

service_structure_tests.py showed that shuffling service times WITHIN each SWE-Gym run (removing their
dependence on the step position, i.e. context growth) leaves the replayed p99 unchanged. This script removes
the run-level service level instead: every attempt's service time is drawn from the distribution of all
attempts of the workload (what the model assumes), keeping step counts, failures and tool calls.
If the replayed p99 then moves toward the model, the empirical-law underestimate comes from runs that are
slow (or fast) throughout, not from step order.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R3-08/across_runs.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_rev import params as get_params, save  # noqa: E402
from service_structure_tests import pooled_draw  # noqa: E402

from agentq.experiments.common import relative_error  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402


def job(spec):
    env, rho = spec
    prm = {**get_params("real_validation_swegym_empirical"), "envs": [env]}
    lat = _latency(prm)
    trajs = _workloads(prm)[env]
    system, _ = calibrated_system(trajs, lat, prm, env)
    tasks = _replay_tasks(trajs, lat)
    alt = pooled_draw(tasks, np.random.default_rng(42))
    rate = rate_for_llm_utilization(system, rho)
    n = prm["n_tasks"]
    model = _pred_dict(system, rate, _options(prm))
    ref = _replay(tasks, lambda s, r: poisson_arrivals(r, rate, n), system, prm)
    cf = _replay(alt, lambda s, r: poisson_arrivals(r, rate, n), system, prm)
    return {"kind": "swegym", "env": env, "rho_llm": rho,
            "counterfactual": "draw service times from the pooled distribution of all attempts",
            "model_p99": model["p99"], "replay_p99": ref["p99"], "counterfactual_p99": cf["p99"],
            "error_vs_replay": relative_error(model["p99"], ref["p99"][0]),
            "error_vs_counterfactual": relative_error(model["p99"], cf["p99"][0])}


def main():
    t0 = time.time()
    specs = [(e, r) for e in ("gpt-4o", "claude") for r in (0.5, 0.8)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(job, specs))
    for r in rows:
        print(r["env"], r["rho_llm"], "err vs replay %+.0f%%  vs across-run draw %+.0f%%" %
              (100 * r["error_vs_replay"], 100 * r["error_vs_counterfactual"]), flush=True)
    save(Path(__file__).parent / "out", "across_runs", {"rows": rows}, {"specs": specs}, t0,
         ".venv/Scripts/python.exe ../R3-08/across_runs.py")


if __name__ == "__main__":
    main()
