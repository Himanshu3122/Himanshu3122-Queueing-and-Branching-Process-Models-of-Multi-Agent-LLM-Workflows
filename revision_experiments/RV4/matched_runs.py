"""SWE-Gym replays in which every run counts, not only the resolved ones (Section 6.6 and 6.7).

The model is calibrated on all runs and, because its success probability is close to 1, predicts the p99 latency
of all runs. The stored SWE-Gym replays measure the latency of the resolved runs only. Here the same replays
(same tasks, rates, seeds and arrivals) are repeated with every run counted, so that prediction and reference
describe the same runs. In sample: Poisson arrivals at rho_L 0.5, 0.8, 0.9 and the Mooncake tool/agent hour at 0.8.
Held out: the three halvings of EXT/run_swegym.py at 0.5, 0.8 and 0.9. Nothing is refitted.
The replay of the resolved runs is repeated too and must equal the stored value.

It also breaks the stored screening-rule points down by workload and rule value (no simulation).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../RV4/matched_runs.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REV), str(REV / "EXT")]
from common_rev import REPO, params as get_params  # noqa: E402
from congestion import congestion_predict  # noqa: E402
from ext_model import ext_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.datasets.azure import rescale_arrivals  # noqa: E402
from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system, load_arrival_trace  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

ENVS = ("gpt-4o", "claude", "all")


def job(spec):
    env, split, rho, arrivals = spec
    prm = get_params("real_validation_swegym_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    train = test = trajs
    if split is not None:
        idx = np.random.default_rng(2000 + split).permutation(len(trajs))
        train, test = [trajs[i] for i in idx[: len(trajs) // 2]], [trajs[i] for i in idx[len(trajs) // 2:]]
    system = calibrated_system(train, lat, {**prm, "step_law": "empirical"}, env)[0]
    if split is None:
        stored = json.loads((REPO / "results/real/full/real_validation_swegym_empirical.json").read_text())
        row = next(r for r in stored["results"]["environments"][env]["rows"] if r["rho_llm"] == rho)
        rate, old = row["rate"], row["references"]["replay_poisson" if arrivals == "poisson" else "replay_mooncake_toolagent"]["p99"][0]
    else:
        rate = rate_for_llm_utilization(system, rho)
        held = json.loads((REV / "EXT/out/ext_swegym.json").read_text())["results"][env]["heldout"]
        old = next(r["replay_p99"] for r in held if r["split"] == split and r["rho_llm"] == rho)
    n = prm["n_tasks"]
    if arrivals == "poisson":
        fn = lambda s, rng: poisson_arrivals(rng, rate, n)  # noqa: E731
    else:
        times = load_arrival_trace({"kind": "mooncake", "path": str(REPO / "data/raw/mooncake/toolagent_trace.jsonl")})[0]
        fn = lambda s, rng: rescale_arrivals(times, rate, n=n, offset_fraction=s / prm["seeds"])  # noqa: E731
    every = [dataclasses.replace(t, success=True) for t in test]
    ref = {"resolved": _replay(_replay_tasks(test, lat), fn, system, prm)["p99"],
           "all": _replay(_replay_tasks(every, lat), fn, system, prm)["p99"]}
    plain, run = classes_for(train, lat, prm, False, False), classes_for(train, lat, prm, False, True)
    pred = {"emp": ext_predict(system, plain, rate, opts)["p99"], "run": ext_predict(system, run, rate, opts)["p99"],
            "run+corr": congestion_predict(system, run, rate, opts)["p99"]}
    if split is None:
        g = json.loads((REPO / "results/real/full/real_validation_swegym.json").read_text())["results"]["environments"][env]["rows"]
        pred["geo"] = next(r["model"]["p99"] for r in g if r["rho_llm"] == rho)
    out = {"env": env, "split": split, "rho_llm": rho, "arrivals": arrivals, "stored_resolved_p99": old, "pred_p99": pred,
           "replay_p99": {k: v[0] for k, v in ref.items()}, "halfwidth": {k: v[1] / v[0] for k, v in ref.items()},
           "error": {k: {m: p / ref[k][0] - 1 for m, p in pred.items()} for k in ref}}
    assert abs(ref["resolved"][0] / old - 1) < 1e-9, spec
    return out


def rule_breakdown():
    rows = json.loads((REV / "EXT/out/rule_arrival_error.json").read_text())["results"]["rows"]
    res = {}
    for wl in ("pooled", "kg", "swegym"):
        w = [r for r in rows if r["workload"] == wl]
        for a, b in ((0, 0.85), (0.85, 0.95), (0.9, 0.95)):
            e = [r["arrival_error_p99"] for r in w if a <= r["x"] < b]
            res[f"{wl}/{a}-{b}"] = {"n": len(e), "exceed": sum(abs(x) > 0.2 for x in e), "min": min(e), "max": max(e),
                                    "mean": float(np.mean(e)), "median": float(np.median(e))}
    return res


if __name__ == "__main__":
    specs = [(e, None, r, "poisson") for e in ENVS for r in (0.5, 0.8, 0.9)] + [(e, None, 0.8, "mooncake") for e in ENVS]
    specs += [(e, k, r, "poisson") for e in ENVS for k in range(3) for r in (0.5, 0.8, 0.9)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(job, specs))
    out = {"rows": rows, "rule_breakdown": rule_breakdown()}
    (REV / "RV4/out/matched_runs.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(r["env"], r["split"], r["rho_llm"], r["arrivals"], *(f"{k}:" + " ".join(f"{m}{100 * x:+.0f}" for m, x in r["error"][k].items()) for k in r["error"]),
              "hw", *(f"{100 * v:.0f}" for v in r["halfwidth"].values()))
    print(json.dumps(out["rule_breakdown"]))
