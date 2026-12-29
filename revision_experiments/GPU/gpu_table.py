"""Write SIMPAT/generated/rev_tab_gpu.tex from GPU/out/gpu_analysis.json."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_REV = HERE.parent
OUT = (_REV.parent / "SIMPAT" / "generated" if (_REV.parent / "SIMPAT").is_dir() else _REV / "generated") / "rev_tab_gpu.tex"


def pct(x):
    v = round(100 * x)
    return ("+" if v > 0 else ("$-$" if v < 0 else "")) + str(abs(v))


def main():
    d = json.loads((HERE / "out" / "gpu_analysis.json").read_text())
    k = d["k_main"]
    rows = {(r["k_L"], r["level"]): r for r in d["levels"]}
    ld = json.loads((HERE / "out" / "gpu_loaddep.json").read_text())["levels"]
    L = {(r["variant"], r["level"]): r for r in ld}
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\footnotesize",
        r"\caption{Loaded vLLM engine (one A100 40~GB, Qwen2.5-7B-Instruct): measured task latency and the "
        r"model's p50 and p99 errors (\%). All model parameters come from the calibration runs only. The Load-dep.\ and +Class variants were chosen after the load runs had been seen (Section~\ref{sec:gpu}). Load: task "
        r"arrival rate as a fraction of the measured saturation rate. Measured: seconds, 95\% bootstrap interval of "
        r"the p99 in brackets. Fixed pool: empirical-law model with $k_L=" + str(k) + r"$ servers of single-request speed "
        r"($\rho_L$: its utilization). Load-dep.: the engine as one load-dependent processor-sharing server with the "
        r"slowdown measured in the calibration ramp. +Class: load-dependent server with one service class per environment.}\label{tab:gpu}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{rrrrrrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Measured (s)} & \multicolumn{2}{c}{Fixed pool} & \multicolumn{2}{c}{Load-dep.} & \multicolumn{2}{c}{+Class} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Load & $\rho_L$ & Tasks & p50 & p99 & p50 & p99 & p50 & p99 & p50 & p99 \\",
        r"\midrule",
    ]
    for lv in (30, 60, 80, 90):
        r = rows[(k, lv)]
        m = r["measured"]
        a, b = L[("little", lv)], L[("little+class", lv)]
        lines.append(
            f"{lv}\\% & {r['rho_llm_model']:.2f} & {m['n_tasks']:,} & {m['p50']:.1f} & "
            f"{m['p99']:.1f} [{m['p99_ci'][0]:.1f}, {m['p99_ci'][1]:.1f}] & {pct(r['base']['err_p50'])} & "
            f"{pct(r['base']['err_p99'])} & {pct(a['err_p50'])} & {pct(a['err_p99'])} & "
            f"{pct(b['err_p50'])} & {pct(b['err_p99'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
    OUT.write_text("\n".join(lines))
    print(OUT.read_text())


if __name__ == "__main__":
    main()
