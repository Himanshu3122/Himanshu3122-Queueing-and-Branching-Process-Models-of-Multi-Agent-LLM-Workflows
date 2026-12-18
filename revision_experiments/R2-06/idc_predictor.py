"""R2-06 / HR-28: is the hour's index of dispersion of counts (IDC) a better predictor of the p99 error than
rho_L x peak-minute ratio? Uses the 28 stored points of results/real/full/real_azure2024.json (geometric law).

IDC = variance / mean of the request counts in windows of W seconds within the hour, W in {1, 10, 60}.
Predictors compared by Spearman correlation with the p99 error (same 28 points): IDC, and rho_L x IDC.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R2-06/idc_predictor.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import REPO, params as get_params, save  # noqa: E402

from agentq.datasets.azure2024 import load_azure2024  # noqa: E402

WINDOWS = (1.0, 10.0, 60.0)


def main():
    t0 = time.time()
    prm = get_params("real_azure2024")
    res = json.loads((REPO / "results/real/full/real_azure2024.json").read_text())["results"]["surge_vs_error"]
    pts = [{"rho": float(rho), "service": h["service"], "hour": h["hour"], "peak": h["peak_ratio_1min"],
            "p99_err": h["error"]["p99"]} for rho, v in res.items() for h in v["hours"]]
    idc = {}
    for name, path in prm["files"].items():
        t = load_azure2024(path, prm["cache_dir"])[0]
        for hour in sorted({p["hour"] for p in pts if p["service"] == name}):
            sel = t[(t >= hour * 3600.0) & (t < (hour + 1) * 3600.0)] - hour * 3600.0
            idc[(name, hour)] = {}
            for w in WINDOWS:
                c = np.histogram(sel, bins=np.arange(0.0, 3600.0 + w, w))[0].astype(float)
                idc[(name, hour)][w] = float(c.var() / c.mean())
        del t
    y = [p["p99_err"] for p in pts]
    out = {"rho_x_peak": stats.spearmanr([p["rho"] * p["peak"] for p in pts], y)[0]}
    for w in WINDOWS:
        out[f"idc_{int(w)}s"] = stats.spearmanr([idc[(p["service"], p["hour"])][w] for p in pts], y)[0]
        out[f"rho_x_idc_{int(w)}s"] = stats.spearmanr([p["rho"] * idc[(p["service"], p["hour"])][w] for p in pts], y)[0]
    out = {k: float(v) for k, v in out.items()}
    save(Path(__file__).parent / "out", "idc_predictor",
         {"spearman": out, "idc": {f"{k[0]}|{k[1]}": v for k, v in idc.items()}, "n_points": len(pts)},
         {"windows": WINDOWS}, t0, ".venv/Scripts/python.exe ../R2-06/idc_predictor.py")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
