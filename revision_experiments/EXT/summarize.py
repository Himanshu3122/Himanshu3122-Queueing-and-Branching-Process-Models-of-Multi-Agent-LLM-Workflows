"""Tables for the extended model, the wait diagnosis, the capacity-planning case study and the rule on other workloads.

Reads   EXT/out/ext_agentinstruct.json, ext_swegym.json, ext_mast.json, wait_diagnosis.json,
        capacity_planning.json, rule_arrival_error.json, rule_ext_model.json (each table is skipped if its file is missing)
Writes  SIMPAT/generated/rev_tab_ext.tex, rev_tab_ext_mast.tex, rev_tab_waitdiag.tex, rev_tab_capacity.tex,
        rev_tab_rule_other.tex, and EXT/out/summary.json (numbers quoted in the text)
Run:    _repo/.venv/Scripts/python.exe EXT/summarize.py     (from revision_experiments/)
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
_REV = HERE.parent
GEN = (_REV.parent / "SIMPAT" / "generated" if (_REV.parent / "SIMPAT").is_dir() else _REV / "generated")
SUMM: dict = {}


def load(name):
    p = OUT / f"{name}.json"
    return json.loads(p.read_text())["results"] if p.exists() else None


def pc(x) -> str:
    if x is None:
        return "--"
    v = round(100 * x)
    return "0" if v == 0 else (f"$-${-v:,}" if v < 0 else f"+{v:,}")


def write(name, text):
    (GEN / name).write_text(text, encoding="utf-8")
    print("wrote", name)


# ------------------------------------------------------------------ extended model on replays
ai, sw = load("ext_agentinstruct"), load("ext_swegym")
if ai and sw:
    V = ("base", "class", "run", "class+run")
    lines = []

    def block(label, res, key, taus):
        ins = {r["rho_llm"]: r for r in res[key]["in_sample"]}
        out = {}
        for r in res[key]["heldout"]:
            out.setdefault(r["rho_llm"], []).append(r)
        SUMM.setdefault(label, {})
        for i, rho in enumerate(sorted(ins)):
            a = ins[rho]
            h = {v: (float(np.mean([x[v] for x in out[rho]])) if v in out[rho][0] else None) for v in V}
            SUMM[label][str(rho)] = {"in": {v: a.get(v) for v in V}, "heldout_mean": h,
                                     "heldout_splits": len(out[rho])}
            first = f"{label} & {taus}" if i == 0 else " & "
            lines.append(f"{first} & {rho:.1f} & " + " & ".join(pc(a.get(v)) for v in V) + " & "
                         + " & ".join(pc(h[v]) for v in V) + r" \\")

    def tau(res, key, variant="run"):
        return ", ".join(f"{t:.2f}" for t in res[key]["tau2"][variant])

    block("AgentInstruct DB", ai, "db", tau(ai, "db"))
    lines.append(r"\addlinespace")
    block("AgentInstruct pooled", ai, "mixed", tau(ai, "mixed"))
    lines.append(r"\addlinespace")
    block("SWE-Gym GPT-4o", sw, "gpt-4o", tau(sw, "gpt-4o"))
    lines.append(r"\addlinespace")
    block("SWE-Gym Claude", sw, "claude", tau(sw, "claude"))
    lines.append(r"\addlinespace")
    block("SWE-Gym both", sw, "all", tau(sw, "all"))
    SUMM["tau2"] = {**{f"agentinstruct/{k}": v["tau2"] for k, v in ai.items()},
                    **{f"swegym/{k}": v["tau2"] for k, v in sw.items()}}
    SUMM["selftest_max"] = max(r["self_test_max_rel_diff"] for v in ai.values() for r in v["in_sample"])
    write("rev_tab_ext.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{p99 error (\%) of the empirical-law model (Emp.) and its extensions against replays of real trajectories (Poisson arrivals): one service class per environment (Class), the run factor (Run), and both. Held out: calibrated on half of the trajectories and compared with the replay of the other half, mean over the splits of Section~\ref{sec:heldout} (AgentInstruct, 5 splits) or 3 random halvings (SWE-Gym). $\tau^2$: estimated variance of the log run factor (one value per class). The four other single-environment AgentInstruct workloads have $\tau^2\le0.002$, and their errors are unchanged. Class variants apply only to pooled workloads; for SWE-Gym both, the classes are the two LLMs.}\label{tab:ext}
\setlength{\tabcolsep}{2.6pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{llrrrrrrrrr}
\toprule
 & & & \multicolumn{4}{c}{In sample} & \multicolumn{4}{c}{Held out} \\
\cmidrule(lr){4-7}\cmidrule(lr){8-11}
Workload & $\tau^2$ & $\rho_L$ & Emp. & Class & Run & Both & Emp. & Class & Run & Both \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------------------------ MAST
ma = load("ext_mast")
if ma:
    ORDER = ["MetaGPT/Claude", "MetaGPT/CodeLlama", "MetaGPT/GPT-4o", "MetaGPT/Qwen",
             "ChatDev/CodeLlama", "ChatDev/GPT-4o", "ChatDev/Qwen"]
    lines, SUMM["mast"] = [], {}
    for g in ORDER:
        r = ma[g]
        a, b = r["in_sample"]["emp"], r["in_sample"]["emp+run"]
        h = {k: {q: np.array([x[k][q] for x in r["heldout"]]) for q in ("p50", "p99")} for k in ("emp", "emp+run")}
        SUMM["mast"][g] = {"tau2": b["tau2"], "in": {"emp": {"p50": a["p50"], "p99": a["p99"]},
                                                     "run": {"p50": b["p50"], "p99": b["p99"]}},
                           "heldout": {k: {q: {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
                                           for q, v in d.items()} for k, d in h.items()}}
        lines.append(
            f"{g} & {b['tau2']:.2f} & {pc(a['p50'])} / {pc(a['p99'])} & {pc(b['p50'])} / {pc(b['p99'])} & "
            f"{pc(h['emp']['p50'].mean())} / {pc(h['emp']['p99'].mean())} & "
            f"{pc(h['emp+run']['p50'].mean())} / {pc(h['emp+run']['p99'].mean())} & "
            f"[{pc(h['emp+run']['p99'].min())}, {pc(h['emp+run']['p99'].max())}] \\\\")
    write("rev_tab_ext_mast.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{Measured zero-load latency of MAST runs: error (\%) of the empirical-law model (variant (b) of Table~\ref{tab:mast}) without and with the run factor, p50 / p99. Held out: mean over the 20 half splits of Table~\ref{tab:mast}, and the range of the p99 error over the splits with the run factor.}\label{tab:ext-mast}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrr}
\toprule
 & & \multicolumn{2}{c}{In sample} & \multicolumn{3}{c}{Held out} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
Group & $\tau^2$ & Emp. & Emp.+run & Emp. & Emp.+run & p99 range \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------------------------ wait diagnosis
wd = load("wait_diagnosis")
if wd:
    NAMES = {"os": "OS", "db": "DB", "alfworld": "ALFWorld", "webshop": "WebShop", "kg": "KG", "mixed": "Pooled"}
    lines, SUMM["wait"] = [], {}
    for env in ("os", "db", "alfworld", "webshop", "kg", "mixed"):
        SUMM["wait"][env] = {}
        for i, r in enumerate(wd[env]):
            p = r["pred"]
            SUMM["wait"][env][str(r["rho_llm"])] = {
                "scv": r["interarrival_scv"], "idc100": r["idc"]["100"], "ratio": r["mean_wait_replay"] / r["mean_wait_eq1"],
                "ca2_needed": r["ca2_needed"], "batch": r["batch_ca2"], "dep_w": r.get("wait_dep"),
                "twp_ratio": (r["task_wait_p99"] / r["task_wait_p99_shuffled"]) if "task_wait_p99" in r else None,
                "err": {k: v["error_p99"] for k, v in p.items()}}
            s = SUMM["wait"][env][str(r["rho_llm"])]
            first = f"{NAMES[env]} & {r['batch_ca2']:.1f}" if i == 0 else " & "
            dep = f"{s['dep_w']:.1f}" if s["dep_w"] is not None else "--"
            tw = f"{s['twp_ratio']:.2f}" if s["twp_ratio"] is not None else "--"
            lines.append(f"{first} & {r['rho_llm']:.1f} & {r['interarrival_scv']:.2f} & {r['idc']['100']:.1f} & "
                         f"{s['ratio']:.2f} & {r['ca2_needed']:.2f} & {dep} & {tw} & "
                         f"{pc(p['ca2_1']['error_p99'])} & {pc(p['ca2_needed']['error_p99'])} & {pc(p['ca2_batch']['error_p99'])} \\\\")
        lines.append(r"\addlinespace")
    lines = lines[:-1]
    write("rev_tab_waitdiag.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{The LLM request stream in the replays of Table~\ref{tab:wait} (Poisson task arrivals). $c^2_{\mathrm{ia}}$: squared CV of request inter-arrival times; IDC: index of dispersion of request counts in windows of 100 mean service times; $W$ ratio: replayed mean wait over Eq.~(\ref{eq:wait}) with $c_{a,L}^2=1$; $c_{a,L}^2$ needed: the value that makes Eq.~(\ref{eq:wait}) reproduce the replayed mean wait; $\E[M^2]/\E[M]$: arrival variability of a compound-Poisson stream of tasks with $M$ LLM calls each; Dep$_W$: the variance ratio Dep.\ of Section~\ref{sec:mast-method} applied to the waits of a task; p99 ratio: p99 of a task's total wait over its value with the waits shuffled across requests. Last three columns: model p99 error with $c_{a,L}^2$ set to 1, to the needed value, and to $\E[M^2]/\E[M]$.}\label{tab:waitdiag}
\setlength{\tabcolsep}{2.4pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrrrrrrr}
\toprule
 & & & & & & & & & \multicolumn{3}{c}{p99 error (\%), $c_{a,L}^2=$} \\
\cmidrule(lr){10-12}
Workload & $\frac{\E[M^2]}{\E[M]}$ & $\rho_L$ & $c^2_{\mathrm{ia}}$ & IDC & $W$ ratio & $c_{a,L}^2$ needed & Dep$_W$ & p99 ratio & 1 & needed & $\frac{\E[M^2]}{\E[M]}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------------------------ capacity planning
cp = load("capacity_planning")
if cp:
    NAMES = {"os": "OS", "db": "DB", "alfworld": "ALFWorld", "webshop": "WebShop", "kg": "KG", "mixed": "Pooled"}
    P = ("geometric", "empirical", "class", "corr", "mmk", "noqueue")
    cg = load("congestion")
    if cg:
        for env in cp:
            for f, pl in cp[env]["plans"].items():
                pl["corr"] = cg["capacity"][env]["plans"][f]["corr"]
    lines, SUMM["capacity"] = [], {}
    tally = {p: {"exact": 0, "under": 0, "over": 0, "n": 0} for p in P}
    for env in ("os", "db", "alfworld", "webshop", "kg", "mixed"):
        r = cp[env]
        SUMM["capacity"][env] = r["plans"]
        for i, (f, pl) in enumerate(r["plans"].items()):
            cells = []
            for p in P:
                if p not in pl:
                    cells.append("--")
                    continue
                k = pl[p]
                cells.append("$>$16" if k is None else str(k))
                if pl["replay_k"] is not None:
                    tally[p]["n"] += 1
                    kk = 17 if k is None else k
                    tally[p]["exact" if kk == pl["replay_k"] else ("under" if kk < pl["replay_k"] else "over")] += 1
            first = NAMES[env] if i == 0 else ""
            lines.append(f"{first} & {float(f):.2f} & {pl['target_s']:.1f} & {pl['replay_k']} & " + " & ".join(cells) + r" \\")
    SUMM["capacity_tally"] = tally
    # choices against the replay in the single-environment cases: same / fewer / more servers
    cnt = {p: [0, 0, 0] for p in P if p != "class"}
    for env in ("os", "db", "alfworld", "webshop", "kg"):
        for pl in cp[env]["plans"].values():
            for p in cnt:
                kk = 17 if pl[p] is None else pl[p]
                cnt[p][0 if kk == pl["replay_k"] else (1 if kk < pl["replay_k"] else 2)] += 1
    lines.append("\\midrule\nCount & & & & " + " & ".join("/".join(map(str, cnt[p])) if p in cnt else "--" for p in P) + r" \\")
    write("rev_tab_capacity.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{Capacity planning: the smallest LLM pool $k_L$ (from 7 to 16) whose p99 meets a target, by replay and by each predictor. The task arrival rate gives $\rho_L=0.8$ at $k_L=8$; $k_T=16$. The target is 1.10 or 1.25 times the replayed p99 at $k_L=16$. A predictor's $k_L$ is the smallest from which all larger pools meet the target. Geom.\ and Emp.: model with the geometric and the empirical step law; Class: empirical law with one service class per environment; +Cong.: empirical law with the congestion correction (one class per environment for the pooled workload); M/M/$k$: empirical law with exponential service; No queue: empirical law without waiting. Count: number of the 10 single-environment cases in which a predictor chooses the same number of servers as the replay / fewer / more.}\label{tab:capacity}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrrrrr}
\toprule
Workload & Target & p99 target (s) & Replay & Geom. & Emp. & Class & +Cong. & M/M/$k$ & No queue \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------------------------ rule on other workloads
ra, rx = load("rule_arrival_error"), load("rule_ext_model")
if ra and rx:
    ev = ra["evaluation"]
    SUMM["rule_split"] = {"arrival": {wl: ev[wl]["arrival"] for wl in ("pooled", "kg", "swegym")}, "all_arrival": ev["all"]["arrival"],
                          "total": {wl: ev[wl]["total"] for wl in ("pooled", "kg", "swegym")},
                          "poisson": {wl: ev[wl]["poisson_error_p99"] for wl in ("pooled", "kg", "swegym")},
                          "spearman_arrival": {wl: ev[wl]["spearman_arrival"] for wl in ("pooled", "kg", "swegym")},
                          "ext": rx}
    EXTV = {"pooled": "class", "swegym": "run"}

    def cell(b):
        return f"{b['within_tol']}/{b['n']} & {pc(b['min'])} to {pc(b['max'])}" if b["n"] else "-- & --"

    lines = []
    for wl, name in (("pooled", "Pooled"), ("kg", "KG"), ("swegym", "SWE-Gym")):
        pe = ev[wl]["poisson_error_p99"]
        xe = rx[wl][EXTV[wl]]["poisson_error_p99"] if wl in EXTV else None
        lines.append(f"{name} & Poisson & -- & -- & -- & -- & {pc(pe['0.7'])}, {pc(pe['0.8'])} & -- & "
                     + (f"{pc(xe['0.7'])}, {pc(xe['0.8'])}" if xe else "--") + r" \\")
        for band, lab in (("below", r"$<0.95$"), ("between", r"$[0.95,1)$"), ("above", r"$\ge1$")):
            a, t = ev[wl]["arrival"][band], ev[wl]["total"][band]
            x = rx[wl][EXTV[wl]]["bands"][band] if wl in EXTV else None
            lines.append(f" & {lab} & {a['n']} & {cell(a)} & {cell(t)} & " + (cell(x) if x else "-- & --") + r" \\")
        lines.append(r"\addlinespace")
    lines = lines[:-1]
    write("rev_tab_rule_other.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{The screening rule (threshold fixed at 0.95) on three workloads, replayed with the real arrivals of the 35 hours of Tables~\ref{tab:rule} and~\ref{tab:rule-heldout} at $\rho_L\in\{0.7,0.8\}$ (3 seeds of 12,031 tasks), by band of $\rho_L$ times the peak-minute ratio. Arrival error: replayed p99 under the real hour against the replayed p99 under Poisson arrivals (reference~3 against reference~2). Total error: model p99 against the replay under the real hour, for the empirical-law model and for the extended model (one class per environment for the pooled workload, the run factor for SWE-Gym; KG has no class or run structure, $\tau^2=0.002$). Within: number of points within $\pm20$\%. Row Poisson: model error against the Poisson replay at $\rho_L=0.7$ and 0.8.}\label{tab:rule-other}
\setlength{\tabcolsep}{2.6pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{llrrrrrrr}
\toprule
 & & & \multicolumn{2}{c}{Arrival error} & \multicolumn{2}{c}{Total, empirical law} & \multicolumn{2}{c}{Total, extended} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Workload & Band & Points & Within & Range (\%) & Within & Range (\%) & Within & Range (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")


# ------------------------------------------------------------------ task-level congestion correction
cg = load("congestion")
if cg and ai and sw:
    NAMES = {"os": "OS", "db": "DB", "alfworld": "ALFWorld", "webshop": "WebShop", "kg": "KG", "mixed": "Pooled"}
    lines, SUMM["congestion"] = [], {}

    def hmean(rows, rho, key):
        v = [r[key] for r in rows if r["rho_llm"] == rho and key in r]
        return float(np.mean(v)) if v else None

    for env in ("os", "db", "alfworld", "webshop", "kg", "mixed"):
        g = cg["agentinstruct"][env]
        ck = "class+corr" if env == "mixed" else "corr"
        for i, row in enumerate([r for r in g["in_sample"] if r["rho_llm"] in (0.8, 0.9)]):
            rho = row["rho_llm"]
            ext_in = ai["mixed"]["in_sample"] if env == "mixed" else None
            e_in = next(r["class"] for r in ai["mixed"]["in_sample"] if r["rho_llm"] == rho) if env == "mixed" else None
            e_out = hmean(ai["mixed"]["heldout"], rho, "class") if env == "mixed" else None
            vals = {"base": row["base"], "ext": e_in, "corr": row[ck], "h_base": hmean(g["heldout"], rho, "base"),
                    "h_ext": e_out, "h_corr": hmean(g["heldout"], rho, ck), "r1_base": row["base_vs_sim"], "r1_corr": row["corr_vs_sim"]}  # no classes: reference 1 has none
            SUMM["congestion"][f"{env}/{rho}"] = vals
            first = NAMES[env] if i == 0 else ""
            lines.append(f"{first} & {rho:.1f} & " + " & ".join(pc(vals[k]) for k in ("base", "ext", "corr", "h_base", "h_ext", "h_corr", "r1_base", "r1_corr")) + r" \\")
        lines.append(r"\addlinespace")
    for env, name in (("gpt-4o", "SWE-Gym GPT-4o"), ("claude", "SWE-Gym Claude"), ("all", "SWE-Gym both")):
        g = cg["swegym"][env]
        for i, row in enumerate([r for r in g["in_sample"] if r["rho_llm"] in (0.8, 0.9)]):
            rho = row["rho_llm"]
            vals = {"base": row["base"], "ext": row["run"], "corr": row["run+corr"], "h_base": hmean(g["heldout"], rho, "base"),
                    "h_ext": hmean(g["heldout"], rho, "run"), "h_corr": hmean(g["heldout"], rho, "run+corr"),
                    "h_corr_splits": [r["run+corr"] for r in g["heldout"] if r["rho_llm"] == rho], "r1_base": None, "r1_corr": None}
            SUMM["congestion"][f"swegym/{env}/{rho}"] = vals
            first = name if i == 0 else ""
            lines.append(f"{first} & {rho:.1f} & " + " & ".join(pc(vals[k]) for k in ("base", "ext", "corr", "h_base", "h_ext", "h_corr", "r1_base", "r1_corr")) + r" \\")
        lines.append(r"\addlinespace")
    lines = lines[:-1]
    d05 = [abs(r["corr"] - r["base"]) for e in ("os", "db", "alfworld", "webshop", "kg") for r in cg["agentinstruct"][e]["in_sample"] if r["rho_llm"] == 0.5]
    SUMM["congestion_rho05_max_change"] = max(d05)
    write("rev_tab_congestion.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{The congestion correction: p99 error (\%) at $\rho_L=0.8$ and 0.9. Emp.: empirical-law model. Ext.: the extension of Section~\ref{sec:ext} that suits the workload (one class per environment for the pooled workload, the run factor for SWE-Gym; none for the single-environment workloads, including DB, whose run factor is not used here). +Cong.: Ext.\ with the congestion correction for correlated waits within a task (Section~\ref{sec:model}). In sample: against the Poisson replay (reference~2). Held out: mean over the held-out halves (5 for AgentInstruct, 3 for SWE-Gym, whose errors differ widely between halves, Section~\ref{sec:saturation}), model calibrated on the other half. Ref.~1: the empirical-law model and the same model with the correction, both without extensions, against the simulation under the model's own assumptions, which has none either.}\label{tab:congestion}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{In sample} & \multicolumn{3}{c}{Held out} & \multicolumn{2}{c}{Ref.~1} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}
Workload & $\rho_L$ & Emp. & Ext. & +Cong. & Emp. & Ext. & +Cong. & Emp. & +Cong. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------------------------ multi-tenant shared pool
mt, mw, ms = load("multitenant"), load("multitenant_reweight"), load("multitenant_seeds")
if mt and mw and ms:
    rw = {(r["work_share_swegym"], r["rho_llm"]): r for r in mw["rows"]}
    sd = {(r["work_share_swegym"], r["rho_llm"]): r for r in ms["rows"]}
    lines, SUMM["multitenant"] = [], []
    for i, r in enumerate(mt["rows"]):
        f, rho = r["work_share_swegym"], r["rho_llm"]
        x, w = sd[(f, rho)], rw[(f, rho)]
        ref = x["replay_p99_pooled"]
        e = x["error_p99_pooled"]
        eo = {k: v / ref["all"] - 1.0 for k, v in w["pred_p99_all"].items()}
        SUMM["multitenant"].append({"f": f, "rho": rho, "task_share": r["task_share_swegym"], "replay": ref,
                                    "replay_ci_half_mean_of_seeds": x["replay_p99_ci_half"],
                                    "replay_mean_of_seeds": x["replay_p99"], "err": e, "err_obs": eo,
                                    "obs_success": w["observed_success"], "seeds": x["seeds"],
                                    "swegym_successes_per_seed": float(np.mean(x["successes_new_seeds"]["swegym"]))})
        first = f"{f:.1f} ({100 * r['task_share_swegym']:.1f}\\%)" if rho == 0.5 else ""
        cells = [f"{ref['agentinstruct']:.0f}", f"{ref['swegym']:.0f}",
                 pc(e["pooled"]["agentinstruct"]), pc(e["class"]["agentinstruct"]), pc(e["class+run+corr"]["agentinstruct"]),
                 pc(e["pooled"]["swegym"]), pc(e["class"]["swegym"]), pc(e["class+run+corr"]["swegym"]),
                 pc(e["pooled"]["all"]), pc(eo["class (obs. success)"]), pc(eo["class+run+corr (obs. success)"])]
        lines.append(f"{first} & {rho:.1f} & " + " & ".join(cells) + r" \\")
        if rho == 0.9 and i < len(mt["rows"]) - 1:
            lines.append(r"\addlinespace")
    nsw = sorted({round(x["swegym_successes_per_seed"]) for x in SUMM["multitenant"]})
    write("rev_tab_multitenant.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{Two tenants share one LLM pool ($k_L=8$) and one tool pool: SWE-Gym (share $f$ of the LLM work; task share in parentheses) and the pooled AgentInstruct workload. Replay: Poisson arrivals, 10 seeds of 12,031 tasks drawn from a workload of 20,000; p99 of the successful tasks of each tenant over all seeds together, in seconds (the SWE-Gym tenant has on average """ + f"{nsw[0]} and {nsw[-1]}" + r""" successful tasks per seed). Errors (\%) of the predicted p99. Single: the empirical-law model calibrated on both tenants as one workload, which gives one prediction for both. Class: one class for SWE-Gym and one per AgentInstruct environment, sharing the wait of the combined pools. +R+C: Class with the run factor and the congestion correction. All tasks: p99 over both tenants; the class columns weight each tenant by its observed success rate instead of the retry formula, which gives SWE-Gym $P_s=1$ (Section~\ref{sec:cost}).}\label{tab:multitenant}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lrrrrrrrrrrrr}
\toprule
 & & \multicolumn{2}{c}{Replay p99 (s)} & \multicolumn{3}{c}{AgentInstruct tenant} & \multicolumn{3}{c}{SWE-Gym tenant} & \multicolumn{3}{c}{All tasks} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
$f$ & $\rho_L$ & AgentI. & SWE-G. & Single & Class & +R+C & Single & Class & +R+C & Single & Class & +R+C \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------------------------ PSA with backlog carryover
ps = load("psa_backlog")
if ps:
    ev = ps["evaluation"]
    SUMM["psa"] = ev
    pc_ = load("psa_closed")
    evc = pc_["evaluation"] if pc_ else None
    if evc:
        SUMM["psa_closed"] = evc
    bands = (("below", r"$<0.95$"), ("between", r"$[0.95,1)$"), ("above", r"$\ge1$"))
    def cell(b):
        return [f"{b['within20']}/{b['n']}", f"{round(100 * b['median_abs'])}", f"{pc(b['min'])} to {pc(b['max'])}"]
    lines = []
    for name, src, pre in (("Open", ev, "psa_total_"), ("Closed", evc, "closed_total_")):
        if src is None:
            continue
        for i, (band, lab) in enumerate(bands):
            cells = cell(ev["all"]["stationary_total"][band])
            for r in ("0.9", "0.95", "0.98"):
                cells += cell(src["all"][f"{pre}{r}"][band])
            lines.append((name if i == 0 else "") + f" & {lab} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    write("rev_tab_psa.tex", r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{Stationary prediction against a pointwise stationary approximation with backlog carryover (PSA) on the 210 real-hour replays of Table~\ref{tab:rule-other} (three workloads, 35 hours, $\rho_L\in\{0.7,0.8\}$), by band of $\rho_L$ times the peak-minute ratio. PSA $\rho_{\max}$: the model is evaluated at each trace minute's utilization, capped at $\rho_{\max}$, with the excess carried to the next minute. Open: the backlog adds a fluid delay to every LLM request of a task. Closed: it delays a task once, because a task issues its requests in sequence (designed after the open variant was seen). Within: points with p99 error within $\pm20$\%; $|e|$: median absolute p99 error (\%); range in \%.}\label{tab:psa}
\setlength{\tabcolsep}{2.5pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{llrrrrrrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{Stationary} & \multicolumn{3}{c}{PSA, $\rho_{\max}=0.90$} & \multicolumn{3}{c}{PSA, $\rho_{\max}=0.95$} & \multicolumn{3}{c}{PSA, $\rho_{\max}=0.98$} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}
Carryover & Band & Within & $|e|$ & Range & Within & $|e|$ & Range & Within & $|e|$ & Range & Within & $|e|$ & Range \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

(OUT / "summary.json").write_text(json.dumps(SUMM, indent=1, default=float))
print("wrote EXT/out/summary.json")
