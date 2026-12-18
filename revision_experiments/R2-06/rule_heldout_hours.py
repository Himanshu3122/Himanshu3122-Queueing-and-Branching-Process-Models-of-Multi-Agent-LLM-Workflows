"""R2-06 / R3-09: test the planning rule (rho_L x peak-minute ratio < 0.95) on hours it was not fitted on.

The rule and its threshold 0.95 were read from 14 Azure 2024 hours (results/real/full/real_azure2024*.json).
This script fixes the threshold IN ADVANCE and replays new hours exactly as real_azure2024 does
(same workload `mixed`, calibration, pools, n_tasks = 12,031, 3 seeds, rho_L in {0.7, 0.8}, thinning without
replacement to n_tasks, rescaling to the target rate):

  * Azure 2024, both services: 7 NEW hours per service (the 14 original hours are excluded), chosen at the
    0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95 quantiles of the peak-minute ratio among the hours with >= 12,031
    requests, so the predictor spans the threshold.
  * BurstGPT part 3 (a different serving system and trace): 7 hours with >= 12,031 requests at the same
    quantiles of their peak-minute ratio.

Pre-stated checks (from the paper's text, before running):
  below 0.95       -> p99 error within +-20%
  0.95 to 1.0      -> mixed
  1.0 and above    -> p99 underestimated (error < 0)

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R2-06/rule_heldout_hours.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import REPO, params as get_params, save  # noqa: E402

from agentq.datasets.azure import rescale_arrivals  # noqa: E402
from agentq.datasets.azure2024 import hourly_surge_index, load_azure2024  # noqa: E402
from agentq.datasets.burstgpt import load_burstgpt  # noqa: E402
from agentq.experiments.common import relative_error  # noqa: E402
from agentq.experiments.paper import _options, _pred_dict  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.experiments.real_azure2024 import _hour_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

QUANTILES = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
THRESHOLD = 0.95
TOL = 0.20


def original_hours() -> set[tuple[str, int]]:
    d = json.loads((REPO / "results/real/full/real_azure2024.json").read_text())["results"]["surge_vs_error"]
    return {(h["service"], int(h["hour"])) for v in d.values() for h in v["hours"]}


def traces(prm: dict) -> dict[str, np.ndarray]:
    out = {f"azure2024_{name}": load_azure2024(path, prm["cache_dir"])[0] for name, path in prm["files"].items()}
    out["burstgpt_part3"] = load_burstgpt("data/raw/burstgpt/BurstGPT_3.csv")["time"].to_numpy(float)
    return out


def pick_hours(name: str, t: np.ndarray, n: int, exclude: set) -> list[dict]:
    idx = hourly_surge_index(t)
    svc = name.replace("azure2024_", "")
    ok = (idx["requests"] >= n) & np.array([(svc, int(h)) not in exclude for h in idx["hour"]])
    hours, peak, share = idx["hour"][ok], idx["peak_ratio"][ok], idx["share_above"][ok]
    order = np.argsort(peak)
    picks = sorted({int(order[round(q * (order.size - 1))]) for q in QUANTILES})
    return [{"trace": name, "hour": int(hours[k]), "peak_ratio_1min": float(peak[k]),
             "surge_share_1min": float(share[k]), "eligible_hours": int(ok.sum())} for k in picks]


def select(prm: dict) -> list[tuple[dict, np.ndarray]]:
    """Pick the hours once in the parent and keep only their timestamps (the full traces need ~1 GB each)."""
    n, excl, out = prm["n_tasks"], original_hours(), []
    for name, t in traces(prm).items():
        for h in pick_hours(name, t, n, excl):
            sel = t[(t >= h["hour"] * 3600.0) & (t < (h["hour"] + 1) * 3600.0)].copy()
            out.append((h, sel))
        del t
    return out


def run(job: tuple[str, float, list]) -> list[dict]:
    law, rho, hours = job
    exp = "real_azure2024" if law == "geometric" else "real_azure2024_empirical"
    prm = get_params(exp)
    lat = _latency(prm)
    trajs = _workloads({**prm, "envs": [prm["workload"]]})[prm["workload"]]
    system, _ = calibrated_system(trajs, lat, prm, prm["workload"])
    tasks = _replay_tasks(trajs, lat)
    n = prm["n_tasks"]
    rate = rate_for_llm_utilization(system, rho)
    model = _pred_dict(system, rate, _options(prm))
    rows = []
    for h, sel in hours:
        # same thinning as agentq.experiments.real_azure2024._hour_arrivals, applied to the hour's own timestamps
        t = sel + 0.0
        ref = _replay(tasks,
                      lambda s, rng, t=t, hour=h["hour"]: rescale_arrivals(_hour_arrivals(t, hour, n, rng), rate),
                      system, prm)
        rows.append({**h, "law": law, "rho_llm": rho, "x": rho * h["peak_ratio_1min"],
                     "replay": {q: ref[q] for q in ("mean", "p50", "p95", "p99", "rho_llm")},
                     "model": {q: model.get(q) for q in ("mean", "p50", "p95", "p99")},
                     "error": {q: relative_error(model.get(q), ref[q][0]) for q in ("mean", "p95", "p99")}})
    return rows


def evaluate(rows: list[dict]) -> dict:
    def band(r):
        return "below" if r["x"] < THRESHOLD else ("between" if r["x"] < 1.0 else "above")
    out = {}
    for b in ("below", "between", "above"):
        sub = [r for r in rows if band(r) == b]
        e = [r["error"]["p99"] for r in sub]
        out[b] = {"n": len(sub),
                  "within_tol": int(sum(abs(v) <= TOL for v in e)),
                  "underestimated": int(sum(v < 0 for v in e)),
                  "p99_err_min": float(min(e)) if e else None, "p99_err_max": float(max(e)) if e else None,
                  "mean_err_abs_max": float(max(abs(r["error"]["mean"]) for r in sub)) if sub else None}
    from scipy import stats
    r, p = stats.spearmanr([r["x"] for r in rows], [r["error"]["p99"] for r in rows])
    out["spearman_x_vs_p99_err"] = {"rho": float(r), "p": float(p), "n": len(rows)}
    return out


def main() -> None:
    t0 = time.time()
    hours = select(get_params("real_azure2024"))
    jobs = [(law, rho, hours) for law in ("geometric", "empirical") for rho in (0.7, 0.8)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = [r for part in ex.map(run, jobs) for r in part]
    res = {"rows": rows, "evaluation": {}}
    for law in ("geometric", "empirical"):
        for tr in ("azure2024", "burstgpt", "all"):
            sub = [r for r in rows if r["law"] == law and (tr == "all" or r["trace"].startswith(tr))]
            res["evaluation"][f"{law}|{tr}"] = evaluate(sub)
    save(Path(__file__).parent / "out", "rule_heldout_hours", res,
         {"quantiles": QUANTILES, "threshold": THRESHOLD, "tolerance": TOL, "rho_llm": [0.7, 0.8],
          "base_params": get_params("real_azure2024"), "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../R2-06/rule_heldout_hours.py")
    print(json.dumps(res["evaluation"], indent=1))


if __name__ == "__main__":
    main()
