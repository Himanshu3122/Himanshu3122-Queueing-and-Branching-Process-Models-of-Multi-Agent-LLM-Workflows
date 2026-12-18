"""Extended model on SWE-Gym (all runs replayed, latency of resolved runs), in sample and held out.

In sample: references are the stored replays of results/real/full/real_validation_swegym_empirical.json
(Poisson arrivals, 3 seeds of 12,031 tasks). Held out: 3 random halvings of the runs (seed 2000+split);
the model is calibrated on one half and compared with a new replay of the other half at the arrival rate
that the train calibration gives for the target rho_L (as in R1-01). Workloads: gpt-4o, claude, and all
(both models pooled; there the classes are the two models).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/run_swegym.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import REPO, params as get_params, save  # noqa: E402
from ext_model import ext_predict  # noqa: E402
from run_agentinstruct import classes_for, rel  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

RHOS = (0.5, 0.8, 0.9)
SPLITS = 3


def variants(trajs, lat, prm, env):
    v = {"run": classes_for(trajs, lat, prm, False, True)}
    if env == "all":
        v["class"] = classes_for(trajs, lat, prm, True, False)
        v["class+run"] = classes_for(trajs, lat, prm, True, True)
    return v


def run_env(env: str):
    prm = get_params("real_validation_swegym_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    stored = json.loads((REPO / "results/real/full/real_validation_swegym_empirical.json").read_text())["results"]["environments"][env]
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    v = variants(trajs, lat, prm, env)
    res = {"tau2": {k: [c.tau2 for c in cl] for k, cl in v.items()}, "in_sample": [], "heldout": []}
    for row in stored["rows"]:
        if row["rho_llm"] not in RHOS:
            continue
        ref = row["references"]["replay_poisson"]["p99"][0]
        out = {"rho_llm": row["rho_llm"], "replay_p99": ref, "base": rel(row["model"]["p99"], ref)}
        for k, cl in v.items():
            out[k] = rel(ext_predict(system, cl, row["rate"], opts)["p99"], ref)
        res["in_sample"].append(out)
    for split in range(SPLITS):
        rng = np.random.default_rng(2000 + split)
        idx = rng.permutation(len(trajs))
        train = [trajs[i] for i in idx[: len(trajs) // 2]]
        test = [trajs[i] for i in idx[len(trajs) // 2:]]
        sys_tr = calibrated_system(train, lat, {**prm, "step_law": "empirical"}, env)[0]
        vt = variants(train, lat, prm, env)
        tasks = _replay_tasks(test, lat)
        for rho in RHOS:
            rate = rate_for_llm_utilization(sys_tr, rho)
            n = prm["n_tasks"]
            ref = _replay(tasks, lambda s, r, rate=rate: poisson_arrivals(r, rate, n), sys_tr, prm)["p99"][0]
            out = {"split": split, "rho_llm": rho, "replay_p99": ref,
                   "base": rel(ext_predict(sys_tr, classes_for(train, lat, prm, False, False), rate, opts)["p99"], ref)}
            for k, cl in vt.items():
                out[k] = rel(ext_predict(sys_tr, cl, rate, opts)["p99"], ref)
            res["heldout"].append(out)
    return env, res


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(ex.map(run_env, ["gpt-4o", "claude", "all"]))
    save(HERE / "out", "ext_swegym", res, {"rho_llm": RHOS, "splits": SPLITS, "split_seed": "2000+split", "design": __doc__},
         t0, ".venv/Scripts/python.exe ../EXT/run_swegym.py")
    for env, r in res.items():
        print(env, "tau2", {k: [round(x, 3) for x in v] for k, v in r["tau2"].items()})
        for x in r["in_sample"]:
            print(f"  in  rho={x['rho_llm']} " + " ".join(f"{k} {100*x[k]:+.0f}" for k in x if k not in ("rho_llm", "replay_p99")))
        for rho in RHOS:
            rows = [x for x in r["heldout"] if x["rho_llm"] == rho]
            keys = [k for k in rows[0] if k not in ("split", "rho_llm", "replay_p99")]
            print(f"  out rho={rho} " + " ".join(f"{k} {100*np.mean([x[k] for x in rows]):+.0f}" for k in keys))


if __name__ == "__main__":
    main()
