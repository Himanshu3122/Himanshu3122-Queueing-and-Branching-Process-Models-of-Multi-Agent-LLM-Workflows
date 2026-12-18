"""Evaluate the task-level congestion correction (congestion.py) without new replays.

References are the stored ones:
  AgentInstruct in sample   results/real/full/real_validation_empirical.json (replay_poisson = ref. 2,
                            sim_model_assumptions = ref. 1), rho_L 0.5/0.8/0.9
  AgentInstruct held out    R1-01/out/heldout_agentinstruct.json (5 half splits, seed 1000+split)
  SWE-Gym in sample/held out EXT/out/ext_swegym.json (replays stored there; 3 halvings, seed 2000+split)
  capacity planning         EXT/out/capacity_planning.json (replayed p99 for k_L = 7..16)
Variants: corr (empirical step law + correlated waits); class+corr (pooled AgentInstruct, one class per
environment); run+corr (SWE-Gym: run-level factor + correlated waits).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/run_congestion.py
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
from congestion import congestion_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _workloads, calibrated_system  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

RHOS = (0.5, 0.8, 0.9)


def rel(a, b):
    return a / b - 1.0


def ai_job(env):
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]

    def variants(tr):
        v = {"corr": classes_for(tr, lat, prm, False, False)}
        if env == "mixed":
            v["class+corr"] = classes_for(tr, lat, prm, True, False)
        return v

    v = variants(trajs)
    stored = json.loads((REPO / "results/real/full/real_validation_empirical.json").read_text())["results"]["environments"][env]
    res = {"in_sample": [], "heldout": []}
    for row in stored["rows"]:
        if row["rho_llm"] not in RHOS:
            continue
        r2 = row["references"]["replay_poisson"]["p99"][0]
        r1 = row["references"]["sim_model_assumptions"]["p99"][0]
        out = {"rho_llm": row["rho_llm"], "replay_p99": r2, "sim_p99": r1,
               "base": rel(row["model"]["p99"], r2), "base_vs_sim": rel(row["model"]["p99"], r1)}
        for k, cl in v.items():
            p = congestion_predict(system, cl, row["rate"], opts)["p99"]
            out[k], out[k + "_vs_sim"] = rel(p, r2), rel(p, r1)
        res["in_sample"].append(out)
        print(env, "in", row["rho_llm"], {k: round(100 * x) for k, x in out.items() if k not in ("rho_llm", "replay_p99", "sim_p99")}, flush=True)
    held = json.loads((HERE.parent / "R1-01/out/heldout_agentinstruct.json").read_text())["results"][env]["rows"]
    for split in sorted({r["split"] for r in held}):
        idx = np.random.default_rng(1000 + split).permutation(len(trajs))
        train = [trajs[i] for i in idx[: len(trajs) // 2]]
        sys_tr = calibrated_system(train, lat, {**prm, "step_law": "empirical"}, env)[0]
        vt = variants(train)
        for r in held:
            if r["split"] != split or r["rho_llm"] not in RHOS:
                continue
            ref = r["replay_test"]["p99"][0]
            out = {"split": split, "rho_llm": r["rho_llm"], "base": r["error"]["empirical_train"]["p99"]}
            for k, cl in vt.items():
                out[k] = rel(congestion_predict(sys_tr, cl, r["rate"], opts)["p99"], ref)
            res["heldout"].append(out)
    return ("agentinstruct", env), res


def sw_job(env):
    prm = get_params("real_validation_swegym_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    ext = json.loads((HERE / "out" / "ext_swegym.json").read_text())["results"][env]
    stored = json.loads((REPO / "results/real/full/real_validation_swegym_empirical.json").read_text())["results"]["environments"][env]
    rates = {r["rho_llm"]: r["rate"] for r in stored["rows"]}

    def variants(tr):
        return {"corr": classes_for(tr, lat, prm, False, False), "run+corr": classes_for(tr, lat, prm, False, True)}

    v = variants(trajs)
    res = {"in_sample": [], "heldout": []}
    for e in ext["in_sample"]:
        rho, ref = e["rho_llm"], e["replay_p99"]
        out = {"rho_llm": rho, "base": e["base"], "run": e["run"]}
        for k, cl in v.items():
            out[k] = rel(congestion_predict(system, cl, rates[rho], opts)["p99"], ref)
        res["in_sample"].append(out)
        print(env, "in", rho, {k: round(100 * x) for k, x in out.items() if k != "rho_llm"}, flush=True)
    for split in sorted({r["split"] for r in ext["heldout"]}):
        idx = np.random.default_rng(2000 + split).permutation(len(trajs))
        train = [trajs[i] for i in idx[: len(trajs) // 2]]
        sys_tr = calibrated_system(train, lat, {**prm, "step_law": "empirical"}, env)[0]
        vt = variants(train)
        for e in ext["heldout"]:
            if e["split"] != split:
                continue
            rate = rate_for_llm_utilization(sys_tr, e["rho_llm"])
            out = {"split": split, "rho_llm": e["rho_llm"], "base": e["base"], "run": e["run"]}
            for k, cl in vt.items():
                out[k] = rel(congestion_predict(sys_tr, cl, rate, opts)["p99"], e["replay_p99"])
            res["heldout"].append(out)
    return ("swegym", env), res


def cap_job(env):
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    sys_e = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    cap = json.loads((HERE / "out" / "capacity_planning.json").read_text())["results"][env]
    cl = classes_for(trajs, lat, prm, env == "mixed", False)
    rows = []
    for r in cap["rows"]:
        se = sys_e.with_updates(**{"llm.servers": r["k"]})
        rows.append({"k": r["k"], "replay_p99": r["replay_p99"],
                     "corr": congestion_predict(se, cl, cap["rate"], opts)["p99"]})
    plans = {}
    for f, pl in cap["plans"].items():
        target = pl["target_s"]
        best = None
        for r in reversed(rows):
            if r["corr"] > target:
                break
            best = r["k"]
        plans[f] = {"target_s": target, "replay_k": pl["replay_k"], "corr": best}
    print(env, "capacity", plans, flush=True)
    return ("capacity", env), {"rows": rows, "plans": plans}


def dispatch(job):
    kind, env = job
    return {"ai": ai_job, "sw": sw_job, "cap": cap_job}[kind](env)


def main() -> None:
    t0 = time.time()
    jobs = [("sw", e) for e in ("all", "gpt-4o", "claude")] + \
           [("ai", e) for e in ("mixed", "kg", "alfworld", "os", "db", "webshop")] + \
           [("cap", e) for e in ("mixed", "kg", "alfworld", "os", "db", "webshop")]
    out = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for (group, env), res in ex.map(dispatch, jobs):
            out.setdefault(group, {})[env] = res
    save(HERE / "out", "congestion", out, {"rho_llm": RHOS, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/run_congestion.py")


if __name__ == "__main__":
    main()
