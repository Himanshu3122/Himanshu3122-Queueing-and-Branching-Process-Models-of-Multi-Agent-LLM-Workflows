"""R3-08 (and the untested causes named in Section 6.3): does the ORDER or the CLASS of service times matter?

Two counterfactual replays, everything else identical to real_validation(_swegym)_empirical:
  1. SWE-Gym (GPT-4o and Claude runs): shuffle the LLM service times WITHIN each run. This removes the
     dependence of service time on step position (context growth) but keeps each run's service times, step
     count, failures and tool calls. If p99 changes, step-dependent service matters for the tail.
  2. Pooled AgentInstruct: replace every attempt's service time by a draw from the pooled service-time
     distribution of all five environments (what the model assumes). This removes the environment-specific
     service level of each trajectory. If the replayed p99 moves toward the model, the pooled-workload bias
     comes from mixing service classes.
Both are compared with the unmodified replay and with the model (empirical step law), Poisson arrivals.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R3-08/service_structure_tests.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import params as get_params, save  # noqa: E402

from agentq.experiments.common import relative_error  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402


def shuffled_within(tasks, rng):
    out = []
    for attempts, ok in tasks:
        s = np.array([a[0] for a in attempts])
        rng.shuffle(s)
        out.append((tuple((float(x), a[1]) for x, a in zip(s, attempts)), ok))
    return out


def pooled_draw(tasks, rng):
    pool = np.array([a[0] for t in tasks for a in t[0]])
    return [(tuple((float(pool[rng.integers(pool.size)]), a[1]) for a in att), ok) for att, ok in tasks]


def job(spec):
    kind, env, rho = spec
    prm = get_params("real_validation_swegym_empirical" if kind == "swegym" else "real_validation_empirical")
    prm = {**prm, "envs": [env]}
    lat = _latency(prm)
    trajs = _workloads(prm)[env]
    system, _ = calibrated_system(trajs, lat, prm, env)
    tasks = _replay_tasks(trajs, lat)
    rng = np.random.default_rng(42)
    alt = shuffled_within(tasks, rng) if kind == "swegym" else pooled_draw(tasks, rng)
    rate = rate_for_llm_utilization(system, rho)
    n = prm["n_tasks"]
    model = _pred_dict(system, rate, _options(prm))
    ref = _replay(tasks, lambda s, r: poisson_arrivals(r, rate, n), system, prm)
    cf = _replay(alt, lambda s, r: poisson_arrivals(r, rate, n), system, prm)
    return {
        "kind": kind, "env": env, "rho_llm": rho,
        "counterfactual": "shuffle service times within each run" if kind == "swegym" else "draw service times from the pooled distribution",
        "model_p99": model["p99"], "replay_p99": ref["p99"], "counterfactual_p99": cf["p99"],
        "error_vs_replay": relative_error(model["p99"], ref["p99"][0]),
        "error_vs_counterfactual": relative_error(model["p99"], cf["p99"][0]),
        "replay_mean": ref["mean"], "counterfactual_mean": cf["mean"],
    }


def main():
    t0 = time.time()
    specs = [("swegym", e, r) for e in ("gpt-4o", "claude") for r in (0.5, 0.8)] + [("agentinstruct", "mixed", r) for r in (0.5, 0.8)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(job, specs))
    for r in rows:
        print(r["kind"], r["env"], r["rho_llm"], "err vs replay %+.0f%%  vs counterfactual %+.0f%%" %
              (100 * r["error_vs_replay"], 100 * r["error_vs_counterfactual"]), flush=True)
    save(Path(__file__).parent / "out", "service_structure_tests", {"rows": rows}, {"specs": specs}, t0,
         ".venv/Scripts/python.exe ../R3-08/service_structure_tests.py")


if __name__ == "__main__":
    main()
