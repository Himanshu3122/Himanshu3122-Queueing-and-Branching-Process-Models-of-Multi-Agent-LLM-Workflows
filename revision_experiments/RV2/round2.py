"""Round-2 revision experiments (Performance Evaluation simulated review, peer-review-PEVA-2026-12-18.md).

Four experiments, all on the six AgentInstruct workloads of the paper, reusing the authors' agentq code and the
extension code of ../EXT unchanged:

  seeds     (R1-05)  12 replay seeds instead of 4 at rho_L 0.8 and 0.9 (seeds 0..11; seeds 0..3 are the paper's),
                     corrected model and corrected model + congestion correction.
  pools     (R1-11)  larger pools: k_L in {32, 64}, k_T = 2 k_L (the paper's 8/16 ratio), rho_L 0.5/0.8/0.9,
                     4 seeds; geometric model, corrected model, corrected + congestion correction.
  noise     (R1-01)  LLM service times with the variability of measured response times: every token-derived
                     service time is multiplied by an independent lognormal factor Z with E[Z] = 1, whose CV is set
                     so that the token-derived part explains a share R2 of the variance (R2 = 0.29, BurstGPT GPT-4;
                     R2 = 0.44, BurstGPT ChatGPT; Section 5.4 of the paper). The model is recalibrated on the
                     perturbed times (mean and CV), as an operator would measure them. One fixed perturbation
                     (seed 7) per workload; 4 replay seeds; rho_L 0.5/0.8/0.9.
  isolated  (R1-02)  the congestion correction against the simulator under the model's own assumptions
                     (reference 1), varying k_L in {4, 8, 32}, LLM service CV in {0.5, 1.0, 2.0} and
                     rho_L in {0.8, 0.9}, for OS and KG (Dep_W 3.13 and 12.23 at rho 0.9; DB, 1.93, is the weakest; KG the strongest among the
                     single-environment workloads); 4 seeds of 19,366 tasks; k_T = 2 k_L.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../RV2/round2.py [seeds|pools|noise|isolated|all]
"""

from __future__ import annotations

import dataclasses
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "EXT"))
from common_rev import params as get_params, save  # noqa: E402
from congestion import congestion_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.experiments.common import aggregate  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import SIM_KEYS, _latency, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.sim.arrivals import poisson_arrivals  # noqa: E402
from agentq.sim.chain import simulate_chain  # noqa: E402
from agentq.sim.replay import simulate_replay  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

ENVS = ["os", "db", "alfworld", "webshop", "kg", "mixed"]
N = 19_366
OUT = HERE / "out"


def rel(a, b):
    return a / b - 1.0


def setup(env):
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    lat = _latency(prm)
    trajs = _workloads(prm)[env]
    emp = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    geo = calibrated_system(trajs, lat, {**prm, "step_law": "geometric"}, env)[0]
    cls = classes_for(trajs, lat, prm, False, False)
    return prm, lat, trajs, emp, geo, cls


def replay(tasks, rate, system, seeds):
    runs = []
    for seed in seeds:
        rng = np.random.default_rng(10_000 + seed)
        arr = poisson_arrivals(rng, rate, N)
        sample = [tasks[i] for i in rng.integers(0, len(tasks), arr.size)]
        runs.append(simulate_replay(sample, arr, system.llm.servers, system.tool, seed=seed))
    return runs


def p99s(runs):
    return [float(r.p99) if hasattr(r, "p99") else float(r["p99"]) for r in runs]


def summarize(runs):
    agg = aggregate(runs, SIM_KEYS, "ci")
    return {"p99": agg["p99"][0], "p99_halfwidth": agg["p99"][1], "mean": agg["mean"][0]}


def job_seeds(env):
    prm, lat, trajs, emp, geo, cls = setup(env)
    opts, tasks = _options(prm), _replay_tasks(trajs, lat)
    rows = []
    for rho in (0.8, 0.9):
        rate = rate_for_llm_utilization(emp, rho)
        runs = replay(tasks, rate, emp, range(12))
        s12, s4 = summarize(runs), summarize(runs[:4])
        base = _pred_dict(emp, rate, opts)["p99"]
        cong = congestion_predict(emp, cls, rate, opts)["p99"]
        rows.append({"rho_llm": rho, "rate": rate, "replay12": s12, "replay4": s4,
                     "err12": {"corrected": rel(base, s12["p99"]), "cong": rel(cong, s12["p99"])},
                     "err4": {"corrected": rel(base, s4["p99"]), "cong": rel(cong, s4["p99"])}})
        print("seeds", env, rho, {k: round(100 * v) for k, v in rows[-1]["err12"].items()},
              "hw12", round(100 * s12["p99_halfwidth"] / s12["p99"]), "hw4", round(100 * s4["p99_halfwidth"] / s4["p99"]), flush=True)
    return ("seeds", env), rows


def job_pools(args):
    env, kl = args
    prm, lat, trajs, emp, geo, cls = setup(env)
    upd = {"llm.servers": kl, "tool.servers": 2 * kl}
    emp, geo = emp.with_updates(**upd), geo.with_updates(**upd)
    opts, tasks = _options(prm), _replay_tasks(trajs, lat)
    rows = []
    for rho in (0.5, 0.8, 0.9):
        rate = rate_for_llm_utilization(emp, rho)
        s = summarize(replay(tasks, rate, emp, range(4)))
        pred = {"geometric": _pred_dict(geo, rate, opts)["p99"], "corrected": _pred_dict(emp, rate, opts)["p99"],
                "cong": congestion_predict(emp, cls, rate, opts)["p99"]}
        rows.append({"rho_llm": rho, "rate": rate, "replay": s, "pred": pred,
                     "err": {k: rel(v, s["p99"]) for k, v in pred.items()}})
        print("pools", env, kl, rho, {k: round(100 * v) for k, v in rows[-1]["err"].items()}, flush=True)
    return ("pools", env, kl), rows


def job_noise(args):
    env, r2 = args
    prm, lat, trajs, emp, geo, cls = setup(env)
    opts, tasks = _options(prm), _replay_tasks(trajs, lat)
    s = np.array([a for t in tasks for a, _ in t[0]])
    m, v = s.mean(), s.var()
    cz2 = v * (1.0 / r2 - 1.0) / (v + m * m)
    sig2 = np.log1p(cz2)
    rng = np.random.default_rng(7)
    noisy = []
    for steps, ok in tasks:
        z = rng.lognormal(-sig2 / 2, np.sqrt(sig2), len(steps))
        noisy.append((tuple((a * zi, nt) for (a, nt), zi in zip(steps, z)), ok))
    sn = np.array([a for t in noisy for a, _ in t[0]])
    upd = {"llm.mean_service": float(sn.mean()), "llm.cv": float(sn.std() / sn.mean())}
    emp_n, geo_n = emp.with_updates(**upd), geo.with_updates(**upd)
    cls_n = [dataclasses.replace(c, mean_service=upd["llm.mean_service"], cv=upd["llm.cv"]) for c in cls]
    rows = []
    for rho in (0.5, 0.8, 0.9):
        rate = rate_for_llm_utilization(emp_n, rho)
        rs = summarize(replay(noisy, rate, emp_n, range(4)))
        pred = {"geometric": _pred_dict(geo_n, rate, opts)["p99"], "corrected": _pred_dict(emp_n, rate, opts)["p99"],
                "cong": congestion_predict(emp_n, cls_n, rate, opts)["p99"]}
        rows.append({"rho_llm": rho, "rate": rate, "replay": rs, "pred": pred,
                     "err": {k: rel(v_, rs["p99"]) for k, v_ in pred.items()}})
        print("noise", env, r2, rho, {k: round(100 * x) for k, x in rows[-1]["err"].items()}, flush=True)
    meta = {"cv_token": float(np.sqrt(v) / m), "cv_noisy": upd["llm.cv"], "cv_factor": float(np.sqrt(cz2)),
            "mean_token": float(m), "mean_noisy": upd["llm.mean_service"]}
    return ("noise", env, r2), {"meta": meta, "rows": rows}


def job_isolated(args):
    env, kl, cv = args
    prm, lat, trajs, emp, geo, cls = setup(env)
    sysx = emp.with_updates(**{"llm.servers": kl, "tool.servers": 2 * kl, "llm.cv": cv})
    clsx = [dataclasses.replace(c, cv=cv) for c in cls]
    opts = _options(prm)
    rows = []
    for rho in (0.8, 0.9):
        rate = rate_for_llm_utilization(sysx, rho)
        runs = [simulate_chain(sysx, rate, N, seed=s) for s in range(4)]
        ref = summarize(runs)
        pred = {"corrected": _pred_dict(sysx, rate, opts)["p99"], "cong": congestion_predict(sysx, clsx, rate, opts)["p99"]}
        rows.append({"rho_llm": rho, "rate": rate, "sim": ref, "pred": pred,
                     "err": {k: rel(v, ref["p99"]) for k, v in pred.items()}})
        print("isolated", env, kl, cv, rho, {k: round(100 * x) for k, x in rows[-1]["err"].items()},
              "hw", round(100 * ref["p99_halfwidth"] / ref["p99"]), flush=True)
    return ("isolated", env, kl, cv), rows


def run(which):
    jobs = []
    if which in ("seeds", "all"):
        jobs += [(job_seeds, e) for e in ENVS]
    if which in ("pools", "all"):
        jobs += [(job_pools, (e, k)) for e in ENVS for k in (32, 64)]
    if which in ("noise", "all"):
        jobs += [(job_noise, (e, r)) for e in ENVS for r in (0.29, 0.44)]
    if which in ("isolated", "all"):
        jobs += [(job_isolated, (e, k, c)) for e in ("os", "kg") for k in (4, 8, 32) for c in (0.5, 1.0, 2.0)]
    t0 = time.time()
    results: dict = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(f, a) for f, a in jobs]
        for fu in futs:
            key, val = fu.result()
            results.setdefault(key[0], {})["/".join(str(x) for x in key[1:])] = val
    for name, res in results.items():
        save(OUT, f"round2_{name}", res,
             {"n_tasks": N, "envs": ENVS, "design": __doc__}, t0,
             f".venv/Scripts/python.exe ../RV2/round2.py {name}")
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "all")
