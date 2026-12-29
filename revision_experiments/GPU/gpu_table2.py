"""Write SIMPAT/generated/rev_tab_gpu2.tex from GPU/out/gpu_analysis2.json (GPU run 2, V100, blind)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = json.loads((HERE / "out" / "gpu_analysis2.json").read_text())
_REV = HERE.parent
OUT = (_REV.parent / "SIMPAT" / "generated" if (_REV.parent / "SIMPAT").is_dir() else _REV / "generated") / "rev_tab_gpu2.tex"


def pc(x):
    r = round(x)
    return "0" if r == 0 else (f"+{r}" if r > 0 else f"$-${-r}")


def n(x):
    return f"{x:,}"


rows = []
for name, label in (("ai7b", "7B"), ("ai3b", "3B")):
    first = True
    for lv in A[name]["levels"]:
        for rep, m in lv["meas"].items():
            e = lv["err"][rep]
            sweep = str(int(rep[-1]) + 1)
            cells = [label if first else "", f"{round(100 * lv['level'])}\\%", sweep, n(m["n_tasks"]),
                     f"{m['p50']:.1f}", f"{m['p99']:.1f} [{m['p99_ci'][0]:.1f}, {m['p99_ci'][1]:.1f}]",
                     pc(e["fixed_corr"]["p50"]), pc(e["fixed_corr"]["p99"]),
                     pc(e["ld_little+class"]["p50"]), pc(e["ld_little+class"]["p99"])]
            rows.append(" & ".join(cells) + r" \\")
            first = False
    rows.append(r"\midrule")
rows.pop()

c = A["ai7b"]["capacity"]
cap = []
for i, r in enumerate(c["runs"]):
    m = r["meas"]
    frac = ("$0.9\\lambda^*$", "$\\lambda^*$", "$1.1\\lambda^*$")[i]
    cap.append(" & ".join([frac, f"{100 * r['rate'] / (c['lambda_star'] / c['lambda_star_over_sat']):.0f}\\%",
                           n(m["n_tasks"]), f"{m['p99']:.1f} [{m['p99_ci'][0]:.1f}, {m['p99_ci'][1]:.1f}]",
                           f"{r['pred_p99']:.1f}", pc(r["err_p99"]), "yes" if r["meets_slo"] else "no"]) + r" \\")

tex = r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{Blind test on a second GPU (one V100 32~GB, float16; Qwen2.5-7B-Instruct and Qwen2.5-3B-Instruct): measured task latency and the errors (\%) of predictions fixed before the load runs. Sweep: two sweeps of the 7B model with the same predictions. Measured: seconds, 95\% bootstrap interval of the p99 in brackets. Fixed pool: empirical-law model with $k_L=KLV$ servers of single-request speed. +Class: load-dependent server with one service class per environment, the variant chosen on the first GPU. Lower panel: capacity test of the 7B model at the predicted largest rate $\lambda^*$ meeting a p99 target of SLOV~s and at $\pm$10\% of it (rate as a fraction of saturation).}\label{tab:gpu2}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrrrrr}
\toprule
 & & & & \multicolumn{2}{c}{Measured (s)} & \multicolumn{2}{c}{Fixed pool} & \multicolumn{2}{c}{+Class} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Model & Load & Sweep & Tasks & p50 & p99 & p50 & p99 & p50 & p99 \\
\midrule
""".replace("KLV", str(A["ai7b"]["k_L"])).replace("SLOV", f"{c['slo_p99_s']:.1f}") + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}

\vspace{4pt}
\begin{tabular}{lrrrrrr}
\toprule
Rate & Load & Tasks & Measured p99 (s) & Predicted p99 (s) & Error & Target met \\
\midrule
""" + "\n".join(cap) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
OUT.write_text(tex)
print(f"wrote {OUT}")
