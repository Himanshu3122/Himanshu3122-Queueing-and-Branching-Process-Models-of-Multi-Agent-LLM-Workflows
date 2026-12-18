"""GPU run 2 (one V100 32 GB, vLLM 0.15.1, fp16): blind predictions against the measured sweeps.

Inputs : GPU/run2_results/results2/ (results2.tar.gz from the rented GPU). The prediction files used are
         the copies the replay client stored next to its results; their SHA-256 must match the hashes
         recorded in the sweep meta files (logged by the client before the first sweep request).
Rule   : the evaluation rule stored inside each prediction file (fixed before the sweeps), i.e.
         task p50 / p99 of all completed tasks, task-level bootstrap 95% interval (2,000 resamples,
         numpy seed 7); for ai7b both sweeps against the same predictions, plus the capacity test.
Run    : (from revision_experiments/_repo)  .venv/Scripts/python.exe ../GPU/gpu_analysis2.py
Output : GPU/out/gpu_analysis2.json and a printed summary.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "run2_results" / "results2"
OUT = HERE / "out" / "gpu_analysis2.json"
VARIANTS = ("fixed_base", "fixed_corr", "fixed_class+corr", "ld_little", "ld_little+class")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def task_lat(path: Path):
    rows = list(csv.DictReader(path.open()))
    lat = np.array([float(r["t_done"]) - float(r["t_send"]) for r in rows if r["kind"] == "task"])
    llm = [r for r in rows if r["kind"] == "llm"]
    failed = sum(r["ok"] != "True" for r in llm)
    return lat, len(llm), failed


def measure(path: Path, boots=2000):
    lat, n_llm, failed = task_lat(path)
    rng = np.random.default_rng(7)
    bs = np.array([np.quantile(rng.choice(lat, lat.size), [0.5, 0.99]) for _ in range(boots)])
    return {"n_tasks": int(lat.size), "n_llm": n_llm, "failed": int(failed), "mean": float(lat.mean()),
            "p50": float(np.quantile(lat, 0.5)), "p99": float(np.quantile(lat, 0.99)),
            "p50_ci": [float(x) for x in np.quantile(bs[:, 0], [0.025, 0.975])],
            "p99_ci": [float(x) for x in np.quantile(bs[:, 1], [0.025, 0.975])]}


def err(pred, meas):
    return None if pred is None else 100.0 * (pred - meas) / meas


def check_hash(cfg, pred_path, metas):
    h = sha(pred_path)
    for m in metas:
        rec = json.loads(m.read_text())["predictions"]["sha256"]
        assert rec == h, f"{cfg}: hash in {m.name} does not match {pred_path.name}"
    return h


def config(name, reps):
    d = RES / name
    pred_path = d / f"predictions_{name}.json"
    metas = [d / f"sweep_meta_rep0.json"] + ([d / "rates_meta_rep0.json"] if name == "ai7b" else [])
    h = check_hash(name, pred_path, metas)
    pred = json.loads(pred_path.read_text())
    out = {"sha256": h, "evaluation_rule": pred["evaluation_rule"], "k_L": pred["k_L"],
           "sat_req_per_s": pred["sat_req_per_s"], "levels": []}
    for row in pred["levels"]:
        lv = int(round(100 * row["level"]))
        rec = {"level": row["level"], "task_rate": row["task_rate"], "pred": {}, "meas": {}, "err": {}}
        for v in VARIANTS:
            if row.get(v):
                rec["pred"][v] = {"p50": row[v]["p50"], "p99": row[v]["p99"]}
        for rep in reps:
            m = measure(d / f"sweep_rho{lv}_rep{rep}.csv")
            rec["meas"][f"rep{rep}"] = m
            rec["err"][f"rep{rep}"] = {v: {"p50": err(rec["pred"][v]["p50"], m["p50"]),
                                           "p99": err(rec["pred"][v]["p99"], m["p99"]),
                                           "p99_in_ci": m["p99_ci"][0] <= rec["pred"][v]["p99"] <= m["p99_ci"][1]}
                                       for v in rec["pred"]}
        out["levels"].append(rec)
    if "capacity" in pred:
        cap = pred["capacity"]
        slo = cap["slo_p99_s"]
        runs = []
        for i, pr in enumerate(cap["predicted"]):
            m = measure(d / f"rate{i}_rep0.csv")
            runs.append({"rate": pr["rate"], "pred_p99": pr["p99"], "meas": m,
                         "meets_slo": m["p99"] <= slo, "err_p99": err(pr["p99"], m["p99"])})
        ok_09 = runs[0]["meets_slo"]
        within = abs(runs[1]["meas"]["p99"] - slo) <= 0.2 * slo
        out["capacity"] = {"slo_p99_s": slo, "lambda_star": cap["lambda_star"],
                           "lambda_star_over_sat": cap["lambda_star_over_sat"], "runs": runs,
                           "meets_slo_at_0.9": ok_09, "within_20pct_of_slo_at_lambda_star": within,
                           "holds": bool(ok_09 and within)}
    return out


def recal():
    a = json.loads((RES / "ai7b" / "calib_meta.json").read_text())
    b = json.loads((RES / "ai7b_recal" / "calib_meta.json").read_text())
    ra = {r["concurrency"]: r for r in a["ramp"]}
    rb = {r["concurrency"]: r for r in b["ramp"]}
    return {"sat_first": a["sat_req_per_s"], "sat_repeat": b["sat_req_per_s"],
            "sat_diff_pct": 100 * (b["sat_req_per_s"] - a["sat_req_per_s"]) / a["sat_req_per_s"],
            "ramp_p50_diff_pct": {n: 100 * (rb[n]["p50_s"] - ra[n]["p50_s"]) / ra[n]["p50_s"] for n in ra if n in rb}}


def sw7b_single():
    rows = list(csv.DictReader((RES / "sw7b" / "calib_single.csv").open()))
    by = {}
    for r in rows:
        if r["out"] == "1":
            by.setdefault(int(r["ctx"]), []).append(float(r["t_done"]) - float(r["t_send"]))
    return {c: float(np.median(v)) for c, v in sorted(by.items())}


def main():
    res = {"ai7b": config("ai7b", (0, 1)), "ai3b": config("ai3b", (0,)), "ai7b_recalibration": recal(),
           "sw7b_single_request_s_out1": sw7b_single()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    for name in ("ai7b", "ai3b"):
        print(f"== {name} (k_L {res[name]['k_L']}, sha {res[name]['sha256'][:8]})")
        for lv in res[name]["levels"]:
            for rep, m in lv["meas"].items():
                e = lv["err"][rep]
                print(f"  rho {lv['level']:.1f} {rep}: n={m['n_tasks']:4d} fail={m['failed']} "
                      f"meas p50 {m['p50']:6.1f} p99 {m['p99']:6.1f} [{m['p99_ci'][0]:.1f},{m['p99_ci'][1]:.1f}] | "
                      + "  ".join(f"{v}: {lv['pred'][v]['p99']:6.1f} ({e[v]['p99']:+.0f}%{'*' if e[v]['p99_in_ci'] else ''})"
                                  for v in lv["pred"]))
                print("      p50 err: " + "  ".join(f"{v} {e[v]['p50']:+.0f}%" for v in lv["pred"]))
        if "capacity" in res[name]:
            c = res[name]["capacity"]
            print(f"  capacity: SLO {c['slo_p99_s']:.1f} s, lambda* {c['lambda_star']:.4f} ({100*c['lambda_star_over_sat']:.0f}% sat)")
            for r in c["runs"]:
                m = r["meas"]
                print(f"    rate {r['rate']:.4f}: n={m['n_tasks']} meas p99 {m['p99']:.1f} [{m['p99_ci'][0]:.1f},{m['p99_ci'][1]:.1f}] "
                      f"pred {r['pred_p99']:.1f} ({r['err_p99']:+.0f}%) meets SLO {r['meets_slo']}")
            print(f"    holds: {c['holds']} (0.9: {c['meets_slo_at_0.9']}, within 20% at lambda*: {c['within_20pct_of_slo_at_lambda_star']})")
    print("recal:", json.dumps(res["ai7b_recalibration"]))
    print("sw7b single (out=1):", res["sw7b_single_request_s_out1"])


if __name__ == "__main__":
    main()
