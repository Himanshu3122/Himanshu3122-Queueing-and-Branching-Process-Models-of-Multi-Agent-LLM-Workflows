"""Predictions for the second GPU run, made from the calibration files only, before any load sweep.

Run 2 (RUN_ON_GPU2.md) calibrates three new configurations first and sends the calibration files back
(calib_pack.tar.gz). This script turns them into the model's predictions; the file it writes is uploaded
to the GPU machine, which logs its SHA-256 before the first request of the matching sweep is sent. No
sweep data of these configurations exist when this script runs.

Configurations, all on one NVIDIA V100 32 GB in float16 (run 1 used an A100 40 GB):
  ai7b   Qwen2.5-7B-Instruct, AgentInstruct (pooled), loads 0.3/0.6/0.8/0.9 of measured saturation,
         plus a capacity test (below)
  ai3b   Qwen2.5-3B-Instruct, AgentInstruct (pooled), loads 0.3/0.6/0.8/0.9
  sw7b   Qwen2.5-7B-Instruct with 32k context, SWE-Gym GPT-4o runs (token counts capped as in
         export_swegym.py), loads 0.5/0.8/0.9

Calibration rule (the same as run 1, gpu_analysis.py and gpu_loaddep.py, fixed before run 1):
  * LLM service time S = a + b ctx + c out, least squares on calib_single.csv (a, b clipped at 0);
  * fixed pool: k_L = round(saturation req/s x mean S over the workload's calls);
  * load-dependent server: slowdown f(n) = mean ramp latency / mean fitted S at concurrency n,
    non-decreasing envelope, interpolated in log n (calib_ramp.csv);
  * tools: the client's law (16 workers, lognormal mean 1 s, CV 1.5).
Variants: fixed pool base / corr / class+corr (AgentInstruct) or run+corr (SWE-Gym); load-dependent
`little` and, for AgentInstruct, `little+class` (one service class per environment).
Primary prediction, fixed here: little+class for ai7b and ai3b, little for sw7b.

Capacity test (ai7b): target SLO = 1.25 x the primary predicted task p99 at 30% load. lambda* = the
largest task rate whose primary predicted p99 meets the SLO (bisection between 0.3 and 0.99 of saturation).
The GPU runs three rates, 0.9 lambda*, lambda*, 1.1 lambda* (capped at 0.99 of saturation).

Run (from revision_experiments/_repo), after extracting calib_pack.tar.gz into GPU/run2_calib/:
    .venv/Scripts/python.exe ../GPU/gpu_predict.py ai7b
    .venv/Scripts/python.exe ../GPU/gpu_predict.py ai3b
    .venv/Scripts/python.exe ../GPU/gpu_predict.py sw7b
Writes GPU/predictions_<config>.json and prints its SHA-256.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "EXT"))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params  # noqa: E402
from congestion import congestion_predict  # noqa: E402
from gpu_loaddep import NMAX, f_of, ld_response_pmf, occupancy  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

import agentq.model as M  # noqa: E402
from agentq.datasets.service import TokenLatencyModel  # noqa: E402
from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _workloads, calibrated_system  # noqa: E402
from agentq.grid import summarize  # noqa: E402
from agentq.queueing import response_pmf, service_pmf  # noqa: E402
from agentq.structure import pool_loads  # noqa: E402

CALIB = HERE / "run2_calib" / "results2"
CONFIGS = {
    "ai7b": {"dir": "ai7b", "model": "Qwen/Qwen2.5-7B-Instruct", "max_len": 8192, "workload": "agentinstruct",
             "levels": [0.3, 0.6, 0.8, 0.9], "primary": "little+class", "capacity": True},
    "ai3b": {"dir": "ai3b", "model": "Qwen/Qwen2.5-3B-Instruct", "max_len": 8192, "workload": "agentinstruct",
             "levels": [0.3, 0.6, 0.8, 0.9], "primary": "little+class", "capacity": False},
    "sw7b": {"dir": "sw7b", "model": "Qwen/Qwen2.5-7B-Instruct", "max_len": 32768, "workload": "swegym",
             "levels": [0.5, 0.8, 0.9], "primary": "little", "capacity": False},
}
_AI = ("Per load: task latency of the completed tasks of the sweep (all tasks, no warm-up removed), p50 and "
       "p99 with a task-level bootstrap 95% interval (2,000 resamples, numpy seed 7), as in run 1.")
EVALUATION = {
    "ai7b": _AI + " Both sweeps (rep 0, rep 1) are compared with the same predictions. Capacity test: measured "
            "task p99 at each of the three rates against the SLO; the prediction holds if the measured p99 meets "
            "the SLO at 0.9 lambda* and is within 20% of it at lambda*.",
    "ai3b": _AI,
    "sw7b": "Per load: request-level p50 and p99 of the LLM response time (all LLM requests of the sweep) and "
            "task-level mean, p50 and p95 of the tasks that arrived in the first 30 of the 40 minutes (each has at "
            "least 20 minutes to finish), each with a bootstrap 95% interval (2,000 resamples, numpy seed 7); "
            "tasks cancelled at the time cap are reported. Task p99 is reported but not used, because a level has "
            "only about 50 to 400 tasks.",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit_latency(res: Path):
    rows = list(csv.DictReader((res / "calib_single.csv").open()))
    X = np.array([[1.0, float(r["ctx"]), float(r["out"])] for r in rows if r["ok"] == "True"])
    y = np.array([float(r["t_done"]) - float(r["t_send"]) for r in rows if r["ok"] == "True"])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    a, b, c = (float(x) for x in coef)
    lat = TokenLatencyModel(overhead_s=max(a, 0.0), prefill_ms_per_token=max(b, 0.0) * 1e3, decode_ms_per_token=c * 1e3)
    return lat, {"overhead_s": a, "prefill_ms_per_token": b * 1e3, "decode_ms_per_token": c * 1e3,
                 "rmse_s": float(np.sqrt(np.mean(resid**2))), "r2": float(1 - resid.var() / y.var()), "n": len(y)}


def slowdown(res: Path, lat: TokenLatencyModel):
    by: dict[int, list[list[float]]] = {}
    for r in csv.DictReader((res / "calib_ramp.csv").open()):
        if r["ok"] != "True":
            continue
        n = int(r["task"])  # the ramp concurrency is stored in the task column
        by.setdefault(n, [[], []])
        by[n][0].append(float(r["t_done"]) - float(r["t_send"]))
        by[n][1].append(lat.service_time(int(r["ctx"]), int(r["out"])))
    ns = np.array(sorted(by))
    f = np.array([np.mean(by[n][0]) / np.mean(by[n][1]) for n in ns])
    return ns, np.maximum.accumulate(f)


def workload(cfg):
    if cfg["workload"] == "agentinstruct":
        prm = get_params("real_validation_empirical")
        prm["envs"] = ["mixed"]
        return prm, _workloads(prm)["mixed"]
    prm = get_params("real_validation_swegym_empirical")
    prm["envs"] = ["gpt-4o"]
    prm["grid"] = {"dt": 0.2, "n": 30_000}  # 6,000 s horizon: SWE-Gym tasks on one GPU take minutes
    trajs = _workloads(prm)["gpt-4o"]
    ml = cfg["max_len"]
    capped = [dataclasses.replace(t, attempts=tuple(
        dataclasses.replace(a, context_tokens=max(1, min(a.context_tokens, ml - a.output_tokens - 8)))
        for a in t.attempts)) for t in trajs]
    exp = json.loads((HERE / "workload_swegym.json").read_text())["envs"]["gpt-4o"]
    assert len(exp) == len(capped) and all(
        [[a.context_tokens, a.output_tokens, a.n_tool_calls] for a in t.attempts] == e for t, e in zip(capped, exp)), \
        "trajectories differ from workload_swegym.json"
    return prm, capped


def main(name: str) -> None:
    t0 = time.time()
    cfg = CONFIGS[name]
    res = CALIB / cfg["dir"]
    calib = json.loads((res / "calib_meta.json").read_text())
    lat, fit = fit_latency(res)
    ns, f = slowdown(res, lat)
    prm, trajs = workload(cfg)
    opts = _options(prm)
    s = np.array([lat.service_time(a.context_tokens, a.output_tokens) for t in trajs for a in t.attempts])
    sat, sat_task = calib["sat_req_per_s"], calib["sat_task_rate"]
    k_exact = sat * s.mean()
    k = max(1, int(round(k_exact)))
    p = {**prm, "llm_servers": k}
    system = calibrated_system(trajs, lat, {**p, "step_law": "empirical"}, name)[0]
    by_env = cfg["workload"] == "agentinstruct"
    cl_corr = classes_for(trajs, lat, p, False, False)
    cl_2 = classes_for(trajs, lat, p, by_env, not by_env)  # class+corr (AgentInstruct) or run+corr (SWE-Gym)
    name2 = "class+corr" if by_env else "run+corr"
    ld_sys = calibrated_system(trajs, lat, {**prm, "step_law": "empirical", "llm_servers": 10_000}, name)[0]
    es, cv = ld_sys.llm.mean_service, ld_sys.llm.cv

    orig = M.response_pmf

    def ld_little(rate):
        def patched(lam, mean, cv_, kk, grid, ca2, dist):
            if kk == 10_000:
                return ld_response_pmf(lam, mean, cv_, grid, dist, ns, f, "little")[0]
            return orig(lam, mean, cv_, kk, grid, ca2, dist)
        M.response_pmf = patched
        try:
            return M.predict(ld_sys, rate, opts)
        finally:
            M.response_pmf = orig

    envs = sorted({t.env for t in trajs})
    k_tool = prm["tool"]["servers"]
    csys = {e: calibrated_system([t for t in trajs if t.env == e], lat,
                                 {**prm, "step_law": "empirical", "llm_servers": 10_000,
                                  "tool": {**prm["tool"], "servers": 10_001}}, e)[0] for e in envs}
    w = {e: sum(t.env == e for t in trajs) / len(trajs) for e in envs}

    def ld_class(rate):
        loads = pool_loads(ld_sys, rate)
        lam = loads.llm_arrival_rate
        pi = occupancy(lam, es, ns, f)
        if pi is None:
            return None
        phi = float(np.dot(np.arange(NMAX + 1), pi)) / (lam * es)

        def patched(lam_, mean, cv_, kk, grid, ca2, dist):
            if kk == 10_000:
                return service_pmf(mean * phi, cv_, grid, dist)
            return orig(loads.tool_arrival_rate, mean, cv_, k_tool if kk == 10_001 else kk, grid, ca2, dist)
        M.response_pmf = patched
        try:
            pmf = sum(w[e] * M.predict(csys[e], rate, opts).pmf for e in envs)
        finally:
            M.response_pmf = orig
        return summarize(pmf / pmf.sum(), opts.grid)

    def stats(pred):
        if pred is None or getattr(pred, "p99", None) is None:
            return None
        return {"mean": pred.mean, "p50": pred.p50, "p95": pred.p95, "p99": pred.p99,
                "tail_mass": float(pred.pmf[-1])}

    out = {"config": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": cfg["model"],
           "max_len": cfg["max_len"], "workload": cfg["workload"], "primary": cfg["primary"],
           "evaluation_rule": EVALUATION[name],
           "calibration_files": {fn: sha(res / fn) for fn in ("calib_single.csv", "calib_ramp.csv", "calib_meta.json")},
           "latency_fit": fit, "sat_req_per_s": sat, "sat_task_rate": sat_task, "mean_service_s": float(s.mean()),
           "cv_service": float(s.std() / s.mean()), "k_exact": k_exact, "k_L": k,
           "slowdown": {"n": ns.tolist(), "f": f.tolist()}, "levels": []}
    for rho in cfg["levels"]:
        rate = rho * sat_task
        lam = pool_loads(system, rate).llm_arrival_rate
        row = {"level": rho, "task_rate": rate, "llm_rate": lam, "rho_L_fixed_pool": lam * system.llm.mean_service / k}
        row["fixed_base"] = stats(M.predict(system, rate, opts))
        for nm, cl in (("fixed_corr", cl_corr), ("fixed_" + name2, cl_2)):
            r = congestion_predict(system, cl, rate, opts)
            row[nm] = {kk: r.get(kk) for kk in ("mean", "p50", "p95", "p99")}
        row["ld_little"] = stats(ld_little(rate))
        if by_env:
            row["ld_little+class"] = ld_class(rate)
        pi = occupancy(lam, es, ns, f)
        row["ld_mean_in_engine"] = float(np.dot(np.arange(NMAX + 1), pi)) if pi is not None else None
        # request level: LLM response time of one request
        rq_fixed = response_pmf(lam, system.llm.mean_service, system.llm.cv, k, opts.grid, opts.ca2, opts.service_dist)
        rq_ld = ld_response_pmf(lam, es, cv, opts.grid, opts.service_dist, ns, f, "little")[0]
        row["request_fixed"] = summarize(rq_fixed, opts.grid) if rq_fixed is not None else None
        row["request_ld"] = summarize(rq_ld, opts.grid) if rq_ld is not None else None
        out["levels"].append(row)
        prim = row["ld_little+class"] if by_env else row["ld_little"]
        print(f"{name} rho={rho}: rate {rate:.4f} tasks/s, primary p50 {prim['p50']:.1f} p99 {prim['p99']:.1f}  "
              f"fixed p99 {row['fixed_base']['p99'] if row['fixed_base'] else float('nan'):.1f}", flush=True)

    if cfg["capacity"]:
        slo = 1.25 * ld_class(0.3 * sat_task)["p99"]
        lo, hi = 0.3 * sat_task, 0.99 * sat_task
        top = ld_class(hi)
        if top is not None and top["p99"] <= slo:
            lam_star = hi
        else:
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                r = ld_class(mid)
                lo, hi = (mid, hi) if r is not None and r["p99"] <= slo else (lo, mid)
            lam_star = lo
        rates = [0.9 * lam_star, lam_star, min(1.1 * lam_star, 0.99 * sat_task)]
        out["capacity"] = {"rule": "SLO = 1.25 x primary p99 at 30% load; lambda* = largest rate meeting it",
                           "slo_p99_s": slo, "lambda_star": lam_star, "lambda_star_over_sat": lam_star / sat_task,
                           "predicted": [{"rate": r, **ld_class(r)} for r in rates]}
        out["capacity_test_rates"] = rates
        print(f"capacity: SLO p99 {slo:.1f} s, lambda* {lam_star:.4f} tasks/s ({100 * lam_star / sat_task:.0f}% of saturation)")
    out["runtime_s"] = time.time() - t0
    path = HERE / f"predictions_{name}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}\nSHA-256 {sha(path)}")


if __name__ == "__main__":
    main(sys.argv[1])
