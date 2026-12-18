"""Extended model on AgentInstruct, in sample and on the held-out halves of R1-01 (no new replays).

References are the stored replays: results/real/full/real_validation_empirical.json (in sample, Poisson
arrivals, 4 seeds of 19,366 tasks) and R1-01/out/heldout_agentinstruct.json (test halves, same splits:
seed 1000+split). Every prediction uses the arrival rate stored with its reference.
Variants: base (corrected model, empirical step law), run (+ run-level factor), class (pooled workload
only: one class per environment), class+run.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/run_agentinstruct.py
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
from ext_model import ServiceClass, ext_predict, run_factor_tau2, self_test  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _workloads, calibrated_system  # noqa: E402

RHOS = (0.5, 0.8, 0.9)
ENVS = ["os", "db", "alfworld", "webshop", "kg", "mixed"]


def classes_for(trajs, lat, prm, by_env: bool, run_level: bool):
    groups = {}
    for t in trajs:
        groups.setdefault(t.env if by_env else "all", []).append(t)
    out = []
    for name, g in groups.items():
        sysc = calibrated_system(g, lat, {**prm, "step_law": "empirical"}, name)[0]
        wf = sysc.workflow
        tau2 = run_factor_tau2([np.array([lat.service_time(a.context_tokens, a.output_tokens) for a in t.attempts])
                                for t in g]) if run_level else 0.0
        out.append(ServiceClass(len(g) / len(trajs), tuple(wf.step_pmf), wf.failure_prob, wf.max_retries,
                                sysc.llm.mean_service, sysc.llm.cv, tau2, wf.fanout, wf.fanout_kind))
    return out


def variants(trajs, lat, prm, env):
    v = {"run": classes_for(trajs, lat, prm, False, True)}
    if env == "mixed":
        v["class"] = classes_for(trajs, lat, prm, True, False)
        v["class+run"] = classes_for(trajs, lat, prm, True, True)
    return v


def rel(a, b):
    return a / b - 1.0


def run_env(env: str) -> dict:
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    opts = _options(prm)
    lat = _latency(prm)
    trajs = _workloads(prm)[env]
    stored = json.loads((REPO / "results/real/full/real_validation_empirical.json").read_text())["results"]["environments"][env]
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    v = variants(trajs, lat, prm, env)
    res = {"tau2": {k: [c.tau2 for c in cl] for k, cl in v.items()}, "in_sample": [], "heldout": []}
    for row in stored["rows"]:
        if row["rho_llm"] not in RHOS:
            continue
        ref = row["references"]["replay_poisson"]["p99"][0]
        out = {"rho_llm": row["rho_llm"], "replay_p99": ref, "base": rel(row["model"]["p99"], ref),
               "self_test_max_rel_diff": self_test(system, row["rate"], opts)}
        for k, cl in v.items():
            out[k] = rel(ext_predict(system, cl, row["rate"], opts)["p99"], ref)
        res["in_sample"].append(out)
    held = json.loads((HERE.parent / "R1-01/out/heldout_agentinstruct.json").read_text())["results"][env]["rows"]
    splits = sorted({r["split"] for r in held})
    for split in splits:
        rng = np.random.default_rng(1000 + split)
        idx = rng.permutation(len(trajs))
        train = [trajs[i] for i in idx[: len(trajs) // 2]]
        sys_tr = calibrated_system(train, lat, {**prm, "step_law": "empirical"}, env)[0]
        vt = variants(train, lat, prm, env)
        for r in held:
            if r["split"] != split or r["rho_llm"] not in RHOS:
                continue
            ref = r["replay_test"]["p99"][0]
            out = {"split": split, "rho_llm": r["rho_llm"], "base": r["error"]["empirical_train"]["p99"]}
            for k, cl in vt.items():
                out[k] = rel(ext_predict(sys_tr, cl, r["rate"], opts)["p99"], ref)
            res["heldout"].append(out)
    return env, res


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(ex.map(run_env, ENVS))
    save(HERE / "out", "ext_agentinstruct", res, {"rho_llm": RHOS, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/run_agentinstruct.py")
    for env, r in res.items():
        print(env, "tau2", {k: [round(x, 3) for x in v] for k, v in r["tau2"].items()})
        for x in r["in_sample"]:
            print(f"  in  rho={x['rho_llm']} " + " ".join(f"{k} {100*x[k]:+.0f}" for k in x if k not in ("rho_llm", "replay_p99", "self_test_max_rel_diff")),
                  f"selftest {x['self_test_max_rel_diff']:.1e}")
        for rho in RHOS:
            rows = [x for x in r["heldout"] if x["rho_llm"] == rho]
            keys = [k for k in rows[0] if k not in ("split", "rho_llm")]
            print(f"  out rho={rho} " + " ".join(f"{k} {100*np.mean([x[k] for x in rows]):+.0f}" for k in keys))


if __name__ == "__main__":
    main()
