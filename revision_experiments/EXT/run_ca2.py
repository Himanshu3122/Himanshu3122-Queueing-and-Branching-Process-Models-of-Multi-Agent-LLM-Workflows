"""The congestion correction with the arrival variability estimated from the calibration data (ca2_estimate.py).

c_a^2 at the LLM pool = IDC, at window delta (the mean time between two requests of a task), of the zero-load
request stream built from the calibration trajectories. The tool pool keeps c_a^2 = 1, as in congestion.py.
Held-out rows estimate c_a^2 from the training half only. Same references as run_congestion.py; capacity plans
re-estimate delta for each k_L.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/run_ca2.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import REPO, params as get_params, save  # noqa: E402
from congestion import congestion_predict  # noqa: E402
from ca2_estimate import idc, zero_load_stream  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.grid import mean as pmf_mean  # noqa: E402
from agentq.model import _join_pmf  # noqa: E402
from agentq.queueing import response_pmf, wait_parameters  # noqa: E402
from agentq.structure import pool_loads, rate_for_llm_utilization  # noqa: E402

RHOS = (0.5, 0.8, 0.9)
N_EST = 19_366
EST_SEEDS = 2


def delta_of(system, rate, opts):
    loads = pool_loads(system, rate)
    es = system.llm.mean_service
    wp = wait_parameters(loads.llm_arrival_rate, es, system.llm.cv, system.llm.servers, 1.0)
    r_t = response_pmf(loads.tool_arrival_rate, system.tool.mean_service, system.tool.cv, system.tool.servers,
                       opts.grid, 1.0)
    join = pmf_mean(_join_pmf(r_t, system.workflow.fanout, system.workflow.fanout_kind), opts.grid) \
        if system.workflow.fanout else 0.0
    return es + wp.mean_wait + join


def estimate(trajs, lat, system, rate, opts, systems_for_delta=None):
    tasks = _replay_tasks(trajs, lat)
    streams = [zero_load_stream(tasks, rate, system.tool, N_EST, 30_000 + s) for s in range(EST_SEEDS)]
    out = []
    for sysd in (systems_for_delta or [system]):
        d = delta_of(sysd, rate, opts)
        out.append(float(np.mean([idc(st, d) for st in streams])))
    return out if systems_for_delta else out[0]


def rel(a, b):
    return a / b - 1.0


def opts_ca2(opts, ca2):
    return replace(opts, ca2=float(ca2), tool_ca2=1.0)


def ai_job(env):
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    cl = classes_for(trajs, lat, prm, env == "mixed", False)
    stored = json.loads((REPO / "results/real/full/real_validation_empirical.json").read_text())["results"]["environments"][env]
    res = {"in_sample": [], "heldout": []}
    for row in stored["rows"]:
        if row["rho_llm"] not in RHOS:
            continue
        ca2 = estimate(trajs, lat, system, row["rate"], opts)
        r2 = row["references"]["replay_poisson"]["p99"][0]
        r1 = row["references"]["sim_model_assumptions"]["p99"][0]
        p = congestion_predict(system, cl, row["rate"], opts_ca2(opts, ca2))["p99"]
        q = congestion_predict(system, cl, row["rate"], opts_ca2(opts, ca2), correlate=False)["p99"]
        res["in_sample"].append({"rho_llm": row["rho_llm"], "ca2": ca2, "ca2_corr": rel(p, r2), "ca2_only": rel(q, r2),
                                 "ca2_corr_vs_sim": rel(p, r1)})
        print(env, row["rho_llm"], round(ca2, 2), round(100 * rel(p, r2)), round(100 * rel(q, r2)), flush=True)
    held = json.loads((HERE.parent / "R1-01/out/heldout_agentinstruct.json").read_text())["results"][env]["rows"]
    for split in sorted({r["split"] for r in held}):
        idx = np.random.default_rng(1000 + split).permutation(len(trajs))
        train = [trajs[i] for i in idx[: len(trajs) // 2]]
        sys_tr = calibrated_system(train, lat, {**prm, "step_law": "empirical"}, env)[0]
        cl_tr = classes_for(train, lat, prm, env == "mixed", False)
        for r in held:
            if r["split"] != split or r["rho_llm"] not in RHOS:
                continue
            ca2 = estimate(train, lat, sys_tr, r["rate"], opts)
            p = congestion_predict(sys_tr, cl_tr, r["rate"], opts_ca2(opts, ca2))["p99"]
            res["heldout"].append({"split": split, "rho_llm": r["rho_llm"], "ca2": ca2,
                                   "ca2_corr": rel(p, r["replay_test"]["p99"][0])})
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
    cl = classes_for(trajs, lat, prm, False, True)
    res = {"in_sample": [], "heldout": []}
    for e in ext["in_sample"]:
        rho = e["rho_llm"]
        ca2 = estimate(trajs, lat, system, rates[rho], opts)
        p = congestion_predict(system, cl, rates[rho], opts_ca2(opts, ca2))["p99"]
        res["in_sample"].append({"rho_llm": rho, "ca2": ca2, "run_ca2_corr": rel(p, e["replay_p99"])})
        print(env, rho, round(ca2, 2), round(100 * rel(p, e["replay_p99"])), flush=True)
    for split in sorted({r["split"] for r in ext["heldout"]}):
        idx = np.random.default_rng(2000 + split).permutation(len(trajs))
        train = [trajs[i] for i in idx[: len(trajs) // 2]]
        sys_tr = calibrated_system(train, lat, {**prm, "step_law": "empirical"}, env)[0]
        cl_tr = classes_for(train, lat, prm, False, True)
        for e in ext["heldout"]:
            if e["split"] != split:
                continue
            rate = rate_for_llm_utilization(sys_tr, e["rho_llm"])
            ca2 = estimate(train, lat, sys_tr, rate, opts)
            p = congestion_predict(sys_tr, cl_tr, rate, opts_ca2(opts, ca2))["p99"]
            res["heldout"].append({"split": split, "rho_llm": e["rho_llm"], "ca2": ca2,
                                   "run_ca2_corr": rel(p, e["replay_p99"])})
    return ("swegym", env), res


def cap_job(env):
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    sys_e = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    cap = json.loads((HERE / "out" / "capacity_planning.json").read_text())["results"][env]
    cl = classes_for(trajs, lat, prm, env == "mixed", False)
    systems = [sys_e.with_updates(**{"llm.servers": r["k"]}) for r in cap["rows"]]
    ca2s = estimate(trajs, lat, sys_e, cap["rate"], opts, systems)
    rows = []
    for r, se, ca2 in zip(cap["rows"], systems, ca2s):
        rows.append({"k": r["k"], "ca2": ca2, "replay_p99": r["replay_p99"],
                     "ca2_corr": congestion_predict(se, cl, cap["rate"], opts_ca2(opts, ca2))["p99"]})
    plans = {}
    for f, pl in cap["plans"].items():
        best = None
        for r in reversed(rows):
            if r["ca2_corr"] > pl["target_s"]:
                break
            best = r["k"]
        plans[f] = {"target_s": pl["target_s"], "replay_k": pl["replay_k"], "ca2_corr": best}
    print(env, "capacity", plans, flush=True)
    return ("capacity", env), {"rows": rows, "plans": plans}


def dispatch(job):
    kind, env = job
    return {"ai": ai_job, "sw": sw_job, "cap": cap_job}[kind](env)


def main():
    t0 = time.time()
    jobs = [("sw", e) for e in ("all", "gpt-4o", "claude")] + \
           [("ai", e) for e in ("mixed", "kg", "alfworld", "os", "db", "webshop")] + \
           [("cap", e) for e in ("mixed", "kg", "alfworld", "os", "db", "webshop")]
    out = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for (group, env), res in ex.map(dispatch, jobs):
            out.setdefault(group, {})[env] = res
    save(HERE / "out", "run_ca2", out, {"design": __doc__}, t0, ".venv/Scripts/python.exe ../EXT/run_ca2.py")


if __name__ == "__main__":
    main()
