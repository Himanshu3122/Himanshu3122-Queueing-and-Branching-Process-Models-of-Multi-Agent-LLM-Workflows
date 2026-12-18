"""R1-01 / R1-23: held-out evaluation of the corrected (and the original) model on AgentInstruct.

For each workload and each of 5 random 50/50 splits of its trajectories:
  * calibrate the model (p, R, LLM service mean/CV, step law) on the TRAIN half only;
  * replay the TEST half through the simulated pools (Poisson arrivals), exactly as in real_validation;
  * the in-sample reference: the model calibrated on the TEST half itself, against the same replay.
The arrival rate is set from the train-calibrated model at the target rho_L (what an operator would do).
Same pools, tool assumptions, seeds, n_tasks and numerical options as real_validation_empirical.

Run (from revision_experiments/_repo):
    .venv/Scripts/python.exe ../R1-01/heldout_agentinstruct.py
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

RHOS = (0.5, 0.8, 0.9)
SPLITS = 5


def run_env(env: str) -> dict:
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    trajs = _workloads(prm)[env]
    lat = _latency(prm)
    out = []
    for split in range(SPLITS):
        rng = np.random.default_rng(1000 + split)
        idx = rng.permutation(len(trajs))
        half = len(trajs) // 2
        train = [trajs[i] for i in idx[:half]]
        test = [trajs[i] for i in idx[half:]]
        tasks = _replay_tasks(test, lat)
        systems = {}
        for law in ("geometric", "empirical"):
            for which, data in (("train", train), ("test", test)):
                systems[(law, which)] = calibrated_system(data, lat, {**prm, "step_law": law}, env)[0]
        for rho in RHOS:
            rate = rate_for_llm_utilization(systems[("empirical", "train")], rho)
            n = prm["n_tasks"]
            ref = _replay(tasks, lambda s, r, rate=rate: poisson_arrivals(r, rate, n), systems[("empirical", "train")], prm)
            row = {"split": split, "rho_llm": rho, "rate": rate, "n_train": len(train), "n_test": len(test),
                   "replay_test": {k: ref[k] for k in ("mean", "p50", "p95", "p99", "rho_llm")}, "error": {}}
            for (law, which), sysm in systems.items():
                pred = _pred_dict(sysm, rate, _options(prm))
                row["error"][f"{law}_{which}"] = {k: relative_error(pred.get(k), ref[k][0]) for k in ("mean", "p50", "p99")}
            out.append(row)
    return {"env": env, "n_trajectories": len(trajs), "rows": out}


def main() -> None:
    t0 = time.time()
    envs = ["os", "db", "alfworld", "webshop", "kg", "mixed"]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = {r["env"]: r for r in ex.map(run_env, envs)}
    prm = get_params("real_validation_empirical")
    save(Path(__file__).parent / "out", "heldout_agentinstruct", res,
         {**prm, "splits": SPLITS, "rho_llm": RHOS, "split_seed": "1000+split", "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../R1-01/heldout_agentinstruct.py")
    for env, r in res.items():
        for rho in RHOS:
            rows = [x for x in r["rows"] if x["rho_llm"] == rho]
            f = lambda key: np.mean([x["error"][key]["p99"] for x in rows])  # noqa: E731
            print(f"{env:9s} rho={rho} p99 err  emp_train {100*f('empirical_train'):+6.1f}  emp_test(in-sample) "
                  f"{100*f('empirical_test'):+6.1f}  geo_train {100*f('geometric_train'):+6.1f}")


if __name__ == "__main__":
    main()
