"""Tables tab:matched and tab:minutes and the untabulated values of the text, from stored results (no simulation).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../RV4/summarize.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path[:0] = [str(REV)]
from common_rev import params as get_params  # noqa: E402

from agentq.experiments.real import _latency, _workloads  # noqa: E402

GEN = REV.parent / "SIMPAT" / "generated" if (REV.parent / "SIMPAT").is_dir() else REV / "generated"
J = lambda p: json.loads((REV / p).read_text())  # noqa: E731


def pc(x):
    v = round(100 * x)
    return "0" if v == 0 else f"+{v}" if v > 0 else f"$-${-v}"


rows = J("RV4/out/matched_runs.json")["rows"]
NAMES = {"gpt-4o": "GPT-4o", "claude": "Claude 3.5 Sonnet", "all": "Both"}
lines = []
for env, name in NAMES.items():
    ins = [r for r in rows if r["env"] == env and r["split"] is None]
    for i, r in enumerate(sorted(ins, key=lambda r: (r["arrivals"] != "poisson", r["rho_llm"]))):
        e = r["error"]
        arr = "Poisson" if r["arrivals"] == "poisson" else "Mooncake"
        cells = [pc(e[k][m]) for m in ("geo", "emp", "run", "run+corr") for k in ("resolved", "all")]
        lines.append(f"{name if i == 0 else ''} & {arr} & {r['rho_llm']:.1f} & " + " & ".join(cells) + f" & {100 * r['halfwidth']['all']:.0f}" + r" \\")
    lines.append(r"\addlinespace")
(GEN / "rev_tab_matched.tex").write_text(r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{SWE-Gym: p99 error (\%) of the same predictions against two readings of the same replays, the latency of the resolved runs only (Res., as in Tables~\ref{tab:swegym-replay}, \ref{tab:ext} and~\ref{tab:congestion}) and the latency of all runs (All), which is what the model predicts. Geom.\ and Emp.: geometric and empirical step law. +Run: empirical law with the run factor. +Run+Cong.: also with the congestion correction. Poisson arrivals or the Mooncake tool/agent hour, 3 seeds of 12,031 tasks. Half-width: half-width of the 95\% interval of the replayed p99 of all runs, in \% of the p99.}\label{tab:matched}
\setlength{\tabcolsep}{3.5pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{llrrrrrrrrrr}
\toprule
 & & & \multicolumn{2}{c}{Geom.} & \multicolumn{2}{c}{Emp.} & \multicolumn{2}{c}{+Run} & \multicolumn{2}{c}{+Run+Cong.} & Half- \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Runs & Arrivals & $\rho_L$ & Res. & All & Res. & All & Res. & All & Res. & All & width \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""", encoding="utf-8")

ra = J("EXT/out/rule_arrival_error.json")["results"]
rate = {(p["workload"], p["rho_llm"]): p["rate"] for p in ra["poisson"]}
sec = lambda n, wl, q, k=1: f"{n / rate[(wl, q)] / 60 / k:,.0f}"  # noqa: E731
spec = [("Azure 2024 and BurstGPT hours", 12_031, wl, lab) for wl, lab in (("pooled", "Pooled"), ("kg", "KG"), ("swegym", "SWE-Gym"))]
spec += [("Azure 2023 hour", 19_366, "pooled", "Pooled"), ("Mooncake tool/agent hour", 23_608, "pooled", "Pooled")]
body = "\n".join(f"{t} & {lab} & {n:,} & " + " & ".join(sec(n, wl, q) for q in (0.7, 0.8)) + r" \\" for t, n, wl, lab in spec)
(GEN / "rev_tab_minutes.tex").write_text(r"""\begin{table}[!htbp]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{How long one minute of an arrival trace lasts in the replays with $k_L=8$ servers, in seconds. The trace is stretched so that its mean rate gives the target $\rho_L$, and an hour with more arrivals is stretched more. With $k_L=32$ the durations are a quarter as long.}\label{tab:minutes}
\begin{tabular}{llrrr}
\toprule
Trace & Workload & Arrivals per hour & $\rho_L=0.7$ & $\rho_L=0.8$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")

fit = J("GPU/out/gpu_analysis.json")["latency_fit"]
p = get_params("real_validation_empirical")
wl = _workloads(p)
mean_s = {e: float(np.mean([(fit["prefill_ms_per_token"] * a.context_tokens + fit["decode_ms_per_token"] * a.output_tokens) / 1e3
                            for t in ts for a in t.attempts])) for e, ts in wl.items()}
(HERE / "out/summary.json").write_text(json.dumps({"gpu_mean_service_s": mean_s, "mean_steps": {e: float(np.mean([t.steps for t in ts])) for e, ts in wl.items()}}, indent=1))
print((GEN / "rev_tab_minutes.tex").read_text()[-420:], mean_s)
