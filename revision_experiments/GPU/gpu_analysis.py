"""Compare the model's task-latency prediction with the loaded vLLM measurement (one A100 40 GB).

Inputs: GPU/extracted/results/ (from results.tar.gz, written by gpu_replay.py on the rented GPU).

Calibration uses only the calibration files, by a rule fixed before any model prediction was
compared with the sweep:
  * LLM service time  = linear fit of single-request latency (calib_single.csv) on context and
    output tokens: S = a + b*ctx + c*out (the paper's TokenLatencyModel form);
  * LLM servers k_L   = round(saturation throughput (calib_ramp) x mean S over the workload calls),
    i.e. the number of batch-1 servers that gives the measured saturation throughput.
  * Tool pool         = the law the client used (16 workers, lognormal mean 1 s, CV 1.5).
The sweep (sweep_rho*.csv) is used only for evaluation: measured task p50/p99 with a task-level
bootstrap 95% interval.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../GPU/gpu_analysis.py
Output: GPU/out/gpu_analysis.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "EXT"))
from common_rev import params as get_params  # noqa: E402
from congestion import congestion_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.datasets.service import TokenLatencyModel  # noqa: E402
from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _workloads, calibrated_system  # noqa: E402
from agentq.model import predict  # noqa: E402

RES = HERE / "extracted" / "results"
LEVELS = (30, 60, 80, 90)


def read(name):
    return list(csv.DictReader((RES / name).open()))


def fit_latency():
    rows = read("calib_single.csv")
    X = np.array([[1.0, float(r["ctx"]), float(r["out"])] for r in rows])
    y = np.array([float(r["t_done"]) - float(r["t_send"]) for r in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    return coef, float(np.sqrt(np.mean(resid**2))), float(1 - resid.var() / y.var()), len(rows)


def measured(level, rng, boots=2000):
    rows = read(f"sweep_rho{level}_rep0.csv")
    lat = np.array([float(r["t_done"]) - float(r["t_send"]) for r in rows if r["kind"] == "task"])
    llm = [r for r in rows if r["kind"] == "llm"]
    failed = sum(r["ok"] != "True" for r in llm)
    bs = np.array([np.quantile(rng.choice(lat, lat.size), [0.5, 0.99]) for _ in range(boots)])
    return {"n_tasks": int(lat.size), "n_llm": len(llm), "failed": int(failed),
            "mean": float(lat.mean()), "p50": float(np.quantile(lat, 0.5)), "p99": float(np.quantile(lat, 0.99)),
            "p50_ci": [float(x) for x in np.quantile(bs[:, 0], [0.025, 0.975])],
            "p99_ci": [float(x) for x in np.quantile(bs[:, 1], [0.025, 0.975])]}


def main():
    t0 = time.time()
    calib = json.loads((RES / "calib_meta.json").read_text())
    sweep = json.loads((RES / "sweep_meta.json").read_text())
    sat = calib["sat_req_per_s"]
    (a, b, c), rmse, r2, nfit = fit_latency()
    lat = TokenLatencyModel(overhead_s=float(max(a, 0.0)), prefill_ms_per_token=float(max(b, 0.0) * 1e3),
                            decode_ms_per_token=float(c * 1e3))

    prm = get_params("real_validation_empirical")
    prm["envs"] = ["mixed"]
    trajs = _workloads(prm)["mixed"]
    s = np.array([lat.service_time(x.context_tokens, x.output_tokens) for t in trajs for x in t.attempts])
    k_exact = sat * s.mean()
    opts = _options(prm)
    out = {"gpu": "NVIDIA A100-PCIE-40GB", "engine": "vLLM 0.15.1", "model": "Qwen/Qwen2.5-7B-Instruct",
           "latency_fit": {"overhead_s": a, "prefill_ms_per_token": b * 1e3, "decode_ms_per_token": c * 1e3,
                           "rmse_s": rmse, "r2": r2, "n": nfit},
           "mean_service_s": float(s.mean()), "cv_service": float(s.std() / s.mean()),
           "ramp_n1_req_per_s": calib["ramp"][0]["req_per_s"], "sat_req_per_s": sat,
           "sat_task_rate": calib["sat_task_rate"], "k_exact": k_exact, "levels": []}
    rng = np.random.default_rng(7)
    meas = {lv: measured(lv, rng) for lv in LEVELS}
    for k in sorted({int(np.floor(k_exact)), int(round(k_exact)), int(np.ceil(k_exact))}):
        p = {**prm, "llm_servers": k}
        system = calibrated_system(trajs, lat, {**p, "step_law": "empirical"}, "mixed")[0]
        v_corr = classes_for(trajs, lat, p, False, False)
        v_class = classes_for(trajs, lat, p, True, False)
        for lv in LEVELS:
            rate = lv / 100 * calib["sat_task_rate"]
            m = meas[lv]
            base = predict(system, rate, opts)
            row = {"k_L": k, "level": lv, "task_rate": rate,
                   "rho_llm_model": rate * len(s) / len(trajs) * s.mean() / k,
                   "measured": m, "base": {"p50": base.p50, "p99": base.p99}}
            for name, cl in (("corr", v_corr), ("class+corr", v_class)):
                r = congestion_predict(system, cl, rate, opts)
                row[name] = {"p50": r["p50"], "p99": r["p99"]}
            for name in ("base", "corr", "class+corr"):
                row[name]["err_p99"] = row[name]["p99"] / m["p99"] - 1
                row[name]["err_p50"] = row[name]["p50"] / m["p50"] - 1
            out["levels"].append(row)
            print(f"k={k} {lv}%  meas p99 {m['p99']:.1f} [{m['p99_ci'][0]:.1f},{m['p99_ci'][1]:.1f}]  "
                  + "  ".join(f"{n} {row[n]['p99']:.1f} ({100 * row[n]['err_p99']:+.0f}%)"
                              for n in ("base", "corr", "class+corr")), flush=True)
    out["k_main"] = int(round(k_exact))
    out["runtime_s"] = time.time() - t0
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "gpu_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "levels"}, indent=1))


if __name__ == "__main__":
    main()
