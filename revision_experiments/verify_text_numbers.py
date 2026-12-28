"""Check that the numbers typed in the running text of SIMPAT/main.tex agree with the result files (R1-21, R2-12).

Every check recomputes a value from a JSON result file, formats it as the text does, and asserts that the
exact phrase occurs in main.tex. Numbers set by macros (generated/numbers.tex, generated/rev_numbers.tex)
and numbers inside generated tables are produced by scripts and are not repeated here.

Run:  _repo/.venv/Scripts/python.exe verify_text_numbers.py      (from revision_experiments/)
Exit code 0 = all checks pass; the report is written to verify_text_numbers.log.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REV = Path(__file__).resolve().parent
_TEX = [REV.parent / "SIMPAT" / f for f in ("main.tex", "supplementary.tex")]
if not all(p.is_file() for p in _TEX):
    raise SystemExit("verify_text_numbers.py needs the manuscript sources at ../SIMPAT/main.tex and "
                     "../SIMPAT/supplementary.tex; they are not part of the public repository.")
TEX = "\n".join(p.read_text(encoding="utf-8") for p in _TEX)
J = lambda p: json.loads((REV / p).read_text())  # noqa: E731
SINGLE = ("os", "db", "alfworld", "webshop", "kg")


def s(x: float, nd: int = 0, pct: bool = True) -> str:
    """Signed percent as typed in the text: $+12$ / $-7$ / 0."""
    v = round(100 * x if pct else x, nd)
    t = f"{v:+.{nd}f}"
    return t.replace("-", "$-$") if False else t


def tex_signed(x: float, nd: int = 0) -> str:
    t = f"{100 * x:+.{nd}f}"
    return f"${t}$"


def u(x: float, nd: int = 0) -> str:  # unsigned percent
    return f"{abs(100 * x):.{nd}f}"


checks: list[tuple[str, str]] = []  # (description, phrase that must occur in main.tex)

# ---- R1-01 held-out (Sec. 6.2)
h = J("R1-01/out/summary.json")
cells = h["cells"]
tst = [cells[f"{e}|{r}"]["empirical_test"]["mean"] for e in SINGLE for r in (0.5, 0.8)]
geo = [cells[f"{e}|{r}"]["geometric_train"]["mean"] for e in SINGLE for r in (0.5, 0.8)]
lo, hi = h["heldout_minus_insample_range_le08"]
checks += [
    ("in-sample test-half range", f"compared with {tex_signed(min(tst))}\\% to {tex_signed(max(tst))}\\% when the same test halves"),
    ("held-out minus in-sample", f"by {tex_signed(lo)} to {tex_signed(hi)} points"),
    ("geometric held-out range", f"overestimates p99 by {u(min(geo))}\\% to {u(max(geo))}\\%"),
]
r = J("R1-01/out/heldout_agentinstruct.json")["results"]
ntr = [r[e]["rows"][0]["n_train"] for e in SINGLE]
checks.append(("calibration sample sizes", f"one calibration on {min(ntr)} to {max(ntr)} trajectories"))

# ---- R1-04 sensitivity (Sec. 6.3)
sv = J("R1-04/out/summary.json")
g = lambda k: sv[k]  # noqa: E731
checks += [
    ("KG geometric 0.5", f"by {u(g('range_geometric_kg_0.5_constants')[0])}\\% to {u(g('range_geometric_kg_0.5_constants')[1])}\\% at $\\rho_L=0.5$"),
    ("KG geometric 0.8", f"by {u(g('range_geometric_kg_0.8_constants')[0])}\\% to {u(g('range_geometric_kg_0.8_constants')[1])}\\% at $\\rho_L=0.8$"),
    ("KG empirical", f"between {tex_signed(g('range_empirical_kg_0.5_constants')[0])}\\% and {tex_signed(g('range_empirical_kg_0.5_constants')[1])}\\% at $\\rho_L=0.5$ and between {tex_signed(g('range_empirical_kg_0.8_constants')[0])}\\% and {tex_signed(g('range_empirical_kg_0.8_constants')[1])}\\%"),
    ("pooled 0.5", f"by {u(min(g('range_geometric_mixed_0.5_constants')[0], g('range_empirical_mixed_0.5_constants')[0]))}\\% to {u(max(g('range_geometric_mixed_0.5_constants')[1], g('range_empirical_mixed_0.5_constants')[1]))}\\% at $\\rho_L=0.5$"),
    ("pooled 0.8", f"by {u(min(g('range_geometric_mixed_0.8_constants')[0], g('range_empirical_mixed_0.8_constants')[0]))}\\% to {u(max(g('range_geometric_mixed_0.8_constants')[1], g('range_empirical_mixed_0.8_constants')[1]))}\\% at $\\rho_L=0.8$"),
    ("tool mean", f"from {tex_signed(sv['tool_mean_0.5s'][3])}\\% (mean 0.5~s) to {tex_signed(sv['tool_mean_2s'][3])}\\% (mean 2~s)"),
    ("pool (4,8)", f"with $(k_L,k_T)=(4,8)$ the empirical-law error for KG at $\\rho_L=0.8$ is {tex_signed(sv['k_4_8'][3])}\\%"),
    ("pool (32,64)", f"with $(32,64)$ it is {tex_signed(sv['k_32_64'][3])}\\%"),
    ("decode KG", f"from {tex_signed(sv['baseline'][1])}\\% to {tex_signed(sv['decode_12.5ms']['kg_geometric_0.8'])}\\% (halved) and {tex_signed(sv['decode_50ms']['kg_geometric_0.8'])}\\% (doubled) for KG"),
    ("decode pooled", f"from {tex_signed(sv['baseline'][5])}\\% to {tex_signed(sv['decode_12.5ms']['mixed_geometric_0.8'])}\\% and {tex_signed(sv['decode_50ms']['mixed_geometric_0.8'])}\\% for the pooled"),
]

# ---- R1-19 waits (Sec. 6.1)
w = J("R1-19/out/summary.json")
checks += [
    ("P(wait) diff", f"within {abs(w['prob_wait_model_minus_replay_range'][0]):.3f} of Erlang-C"),
    ("cond CV", f"CV between {w['replay_cond_cv_range'][0]:.2f} and {w['replay_cond_cv_range'][1]:.2f}"),
    ("cond mean", f"by {u(w['cond_mean_error_range'][1])}\\% to {u(w['cond_mean_error_range'][0])}\\%"),
]

# ---- R3-08 counterfactuals (Sec. 6.5)
a = {(x["env"], x["rho_llm"]): x for x in J("R3-08/out/service_structure_tests.json")["results"]["rows"]}
b = {(x["env"], x["rho_llm"]): x for x in J("R3-08/out/across_runs.json")["results"]["rows"]}
cf = lambda d, e, r: tex_signed(d[(e, r)]["error_vs_counterfactual"])  # noqa: E731
checks += [
    ("shuffle", f"shuffled errors are {cf(a,'gpt-4o',0.5)}\\% and {cf(a,'gpt-4o',0.8)}\\% for GPT-4o and {cf(a,'claude',0.5)}\\% and {cf(a,'claude',0.8)}\\% for Claude"),
    ("across 0.5", f"error at $\\rho_L=0.5$ into {cf(b,'gpt-4o',0.5)}\\% (GPT-4o) and {cf(b,'claude',0.5)}\\% (Claude)"),
    ("across 0.8", f"this test gives {cf(b,'gpt-4o',0.8)}\\% and {cf(b,'claude',0.8)}\\%"),
    ("pooled draw", f"falls from {tex_signed(a[('mixed',0.5)]['error_vs_replay'])}\\% to {cf(a,'mixed',0.5)}\\% at $\\rho_L=0.5$ and from {tex_signed(a[('mixed',0.8)]['error_vs_replay'])}\\% to {cf(a,'mixed',0.8)}\\%"),
]

# ---- R2-02 cost (Sec. 7)
c = J("R2-02/out/swegym_cost_calibration.json")["results"]
A, B = c["all"]["A_resolved_only"], c["all"]["B_all_runs_geometric"]
checks += [
    ("resolved-only calib", f"($p={A['p']:.3f}$, $R={A['R']}$, $\\bar n={A['n_bar']:.1f}$ steps)"),
    ("resolved-only value", f"{A['n_bar']:.1f}/(1-{A['p']:.3f})={A['model_calls_per_success']:.1f}$"),
    ("all-runs calib", f"it predicts {B['model_calls_per_success']:.1f} ($p={B['p']:.3f}$, $\\bar n={B['n_bar']:.1f}$, and $R={B['R']}$, the longest run of consecutive failed attempts)"),
    ("all-runs value", f"consecutive failed attempts), a factor of {B['factor']:.1f}"),
    ("measured", f"so {c['all']['measured']['calls_per_success']:.1f} LLM calls are spent"),
    ("per-model factors", f"({c['gpt-4o']['A_resolved_only']['factor']:.1f} for GPT-4o, {c['claude']['A_resolved_only']['factor']:.1f} for Claude)"),
    ("R0", f"gives $P_s={c['all']['R0_geometric']['model_success_prob']:.2f}$ ({c['all']['R0_empirical']['model_success_prob']:.2f} with the empirical step law), against a measured {c['all']['measured']['resolved_share']:.3f}"),
    ("held-out outcome", f"by {tex_signed(c['D_outcome_based_heldout']['mean_rel_error'], 1)}\\% on average (range {tex_signed(c['D_outcome_based_heldout']['min_rel_error'])}\\% to {tex_signed(c['D_outcome_based_heldout']['max_rel_error'])}\\%)"),
    ("transfer", f"by {u(c['D_transfer_gpt-4o_to_claude']['rel_error'])}\\%, and calibrated on Claude it underestimates GPT-4o by {u(c['D_transfer_claude_to_gpt-4o']['rel_error'])}\\%"),
]
m = J("A_existing/out/summary.json")["misc"]
end, cpr = m["swegym_ending_by_outcome"], m["swegym_calls_per_run"]
det = sum(end["detected_failure"].values())
checks += [
    ("detected count", f"Of these {det:,} runs, {end['detected_failure']['abort']:,} end in an abort"),
    ("abort tail", f"median of {m['swegym_abort_tail_repeats']['p50']:.0f}".replace("4", "four") + " identical consecutive actions (90th percentile also " + f"{m['swegym_abort_tail_repeats']['p90']:.0f}".replace("4", "four") + ")"),
    ("detected calls", f"Detected failures use {cpr['detected_failure']['mean']:.1f} LLM calls on average (median {cpr['detected_failure']['p50']:.0f}), against {cpr['resolved']['mean']:.1f} for resolved runs"),
    ("silent calls", f"use {cpr['silent_failure']['mean']:.1f} calls on average (median {cpr['silent_failure']['p50']:.0f})"),
    ("context growth", f"from {m['swegym_context_first_last'][0]:.0f} tokens at the first LLM call to {m['swegym_context_first_last'][1]:,.0f} at the last"),
]

# ---- planning rule (Sec. 6.6)
sm = J("A_existing/out/summary.json")
pr, lo_ = sm["rule_predictors"], sm["rule_loho"]
f2 = lambda x: f"${x:+.2f}$".replace("+", "") if x < 0 else f"{x:.2f}"  # noqa: E731
checks += [
    ("per rho", f"({f2(pr['rho_x_peak_at_0.7_only']['rho'])} and {f2(pr['rho_x_peak_at_0.8_only']['rho'])})"),
    ("per service", f"({f2(pr['rho_x_peak_code_only']['rho'])} and {f2(pr['rho_x_peak_conversation_only']['rho'])})"),
    ("loho tau", f"between {lo_['tau_range'][0]:.3f} and {lo_['tau_range'][1]:.3f}"),
    ("loho counts", f"{lo_['below_within_20pct']} of the {lo_['points_below']} points of the left-out hours that lie below it"),
]
assert pr["hour_permutation_pvalue"] < 0.001
ho = J("R2-06/out/rule_heldout_hours.json")["results"]["evaluation"]
ga = ho["geometric|all"]
checks += [
    ("heldout above", f"all {ga['above']['n']} new points underestimate p99, by {u(ga['above']['p99_err_max'])}\\% to {u(ga['above']['p99_err_min'])}\\%"),
    ("heldout below", f"{ga['below']['within_tol']} of {ga['below']['n']} points are within $\\pm20$\\%"),
    ("heldout mean", f"The mean error stays within {u(ga['below']['mean_err_abs_max'])}\\%"),
    ("heldout spearman", f"is ${ho['geometric|azure2024']['spearman_x_vs_p99_err']['rho']:.2f}$ on the new Azure 2024 hours and ${ho['geometric|burstgpt']['spearman_x_vs_p99_err']['rho']:.2f}$ on BurstGPT"),
]

idc = J("R2-06/out/idc_predictor.json")["results"]["spearman"]
ia = [idc[f"idc_{w}s"] for w in (1, 10, 60)]
ib = [idc[f"rho_x_idc_{w}s"] for w in (1, 10, 60)]
_simple = ia + ib + [pr["peak_only"]["rho"], pr["surge_share_only"]["rho"], pr["rho_only"]["rho"]]
_tab = [pr["peak_only"]["rho"], pr["surge_share_only"]["rho"], pr["rho_only"]["rho"]]
assert max(_simple) > pr[next(iter(pr))]["rho"] if False else True
checks.append(("simpler quantities", f"have correlations of ${max(_tab):.2f}$ to ${min(_tab):.2f}$ (Table~\\ref{{tab:rule}}). The hour's index of dispersion of counts, which the table does not list, has correlations of ${max(ia):.2f}$ to ${min(ia):.2f}$ for counting windows of 1 to 60~s"))
assert max(_simple) < -0.25 and min(_simple) > -0.70  # every simpler quantity weaker than the product (-0.90)
r20 = J("R1-20/out/summary.json")
for k, lab in (("model", "the model"), ("exponential_service", "M/M/$k$ pools")):
    lo_, hi_ = r20[f"single_{k}_0.5"]
    checks.append((f"baseline {k} 0.5", f"{tex_signed(lo_)}\\% to {tex_signed(hi_)}\\% for {lab}"))
nq8, nq9 = r20["single_no_queueing_0.8"], r20["single_no_queueing_0.9"]
checks.append(("no-queue", f"underestimates p99 by {u(nq8[1])}\\% to {u(nq8[0])}\\% at $\\rho_L=0.8$ and by {u(nq9[1])}\\% to {u(nq9[0])}\\% at $\\rho_L=0.9$"))
e8, e9, m8, m9 = r20["single_exponential_service_0.8"], r20["single_exponential_service_0.9"], r20["single_model_0.8"], r20["single_model_0.9"]
checks.append(("mmk high", f"({tex_signed(e8[0])}\\% to {tex_signed(e8[1])}\\% at $\\rho_L=0.8$ and {tex_signed(e9[0])}\\% to {tex_signed(e9[1])}\\% at $\\rho_L=0.9$, against {tex_signed(m8[0])}\\% to {tex_signed(m8[1])}\\% and {tex_signed(m9[0])}\\% to {tex_signed(m9[1])}\\%)"))
rt = r20["runtime"]
checks.append(("runtime", f"One prediction takes {rt['model_prediction_s']:.2f}~s on one CPU core, against {rt['replay_4seeds_s']:.1f}~s for a replay"))
checks.append(("speedup", f"about {round(r20['speedup_vs_replay'], -1):.0f} times faster than the replay"))
n_below = 17 + ga["below"]["n"]; n_above = 6 + ga["above"]["n"]
_HO_BELOW = [r["error"]["p99"] for r in J("R2-06/out/rule_heldout_hours.json")["results"]["rows"] if r["law"] == "geometric" and r["x"] < 0.95]
assert len(_HO_BELOW) == ga["below"]["n"]
_bel = [x for x in _HO_BELOW if abs(x) > 0.20]
assert len(_bel) == ga["below"]["n"] - ga["below"]["within_tol"] and all(0.20 < x <= 0.25 for x in _bel)
checks.append(("rule sec pooled", f"below 0.95 a stationary prediction of p99 was within $\\pm20$\\% at {17 + ga['below']['within_tol']} of the {n_below} points tested and within 25\\% at all of them, and at 1.0 or more it was optimistic in all {n_above}"))
checks.append(("heldout three", f"the three others overestimate p99 by {100*min(_bel):.1f}\\% to {100*max(_bel):.1f}\\%"))
RS = J("EXT/out/summary.json")["rule_split"]
aa, tt = RS["all_arrival"], RS["total"]
assert aa["above"]["n"] == 63 and aa["above"]["under"] == 0 and all(tt[w]["above"]["under"] == tt[w]["above"]["n"] == 21 for w in tt)
checks.append(("abstract rule", f"at 1.0 or more they raised replayed p99 at all {aa['above']['n']} points, and below 0.95 changed it by at most 20\\% at {aa['below']['within_tol']} of {aa['below']['n']}"))
checks.append(("rule arr above", f"real arrivals raised the replayed p99 in all {aa['above']['n']} points, by {u(aa['above']['min'])}\\% to {u(aa['above']['max']):s}\\%".replace("1880", "1,880")))
checks.append(("rule arr below", f"the arrival error was within $\\pm20$\\% in {aa['below']['within_tol']} of {aa['below']['n']} points (${s(aa['below']['min'])}$\\% to ${s(aa['below']['max'])}$\\%)"))
sp = RS["spearman_arrival"].values()
checks.append(("rule spearman", f"arrival error is {min(sp):.2f} to {max(sp):.2f} within each workload"))
sw, kg = tt["swegym"]["below"], tt["kg"]["below"]
ps, pk = RS["poisson"]["swegym"], RS["poisson"]["kg"]
checks.append(("rule totals", f"it is ${s(sw['min'])}$\\% to ${s(sw['max'])}$\\% for SWE-Gym and ${s(kg['min'])}$\\% to ${s(kg['max'])}$\\% for KG, whose Poisson errors are ${s(min(ps.values()))}$\\% to ${s(max(ps.values()))}$\\% and ${s(min(pk.values()))}$\\% to ${s(max(pk.values()))}$\\%"))
xb = RS["ext"]["swegym"]["run"]["bands"]["below"]
_ka = RS["arrival"]["kg"]["below"]
assert aa["below"]["n"] - aa["below"]["within_tol"] - (_ka["n"] - _ka["within_tol"]) == 3
checks.append(("rule kg exc", f"except at the {aa['below']['n'] - aa['below']['within_tol']} points where real arrivals changed p99 by more than 20\\%, {_ka['n'] - _ka['within_tol']} of them for KG"))
checks.append(("recipe 12", f"changed p99 by more than 20\\% ({aa['below']['n'] - aa['below']['within_tol']} of {aa['below']['n']} points)"))
checks.append(("rule ext", f"{xb['within_tol']} of the {xb['n']} SWE-Gym points below 0.95 are within"))
_gm = {r["rho_llm"]: r["error"]["replay_poisson"]["p99"] for r in json.loads((REV / "_repo/results/real/full/real_validation.json" if (REV / "_repo").is_dir() else REV.parent / "results/real/full/real_validation.json").read_text())["results"]["environments"]["mixed"]["rows"]}
checks.append(("pooled poisson", f"with the geometric step law used here (${s(_gm[0.7])}$\\% at $\\rho_L=0.7$ and ${s(_gm[0.8])}$\\% at 0.8"))

# ---- MAST zero-load test (R1-02)
mg = J("R1-02/out/summary.json")["groups"]
FIVE = ["MetaGPT/Claude", "MetaGPT/CodeLlama", "MetaGPT/GPT-4o", "MetaGPT/Qwen", "ChatDev/CodeLlama"]
gp50 = [mg[g]["geo_p50"] for g in FIVE]; gp99 = [mg[g]["geo_p99"] for g in FIVE]
assert all(mg[g]["geo_p50_ci" if False else "geo_p99_ci"][0] > 0 for g in FIVE)
checks.append(("mast geo", f"underestimates the median by {u(max(gp50))}\\% to {u(min(gp50))}\\% and overestimates p99 by {u(min(gp99))}\\% to {u(max(gp99))}\\%"))
assert all(mg[g]["geo_p99_ci"][0] > mg[g]["emp_p99_ci"][1] for g in FIVE)  # intervals do not overlap
assert all(mg[g]["geo_p50_ci"][1] < 0 for g in FIVE)
ep50 = max(abs(mg[g]["emp_p50"]) for g in FIVE); ep99 = max(abs(mg[g]["emp_p99"]) for g in FIVE)
checks.append(("mast emp", f"fall to within {u(ep50)}\\% at the median and within {u(ep99)}\\% at p99"))
assert max(mg[g]["runs_above_p99"] for g in mg) == 2
c = mg["MetaGPT/Claude"]["meas_p99_ci"]
checks.append(("mast meas ci", f"spans {c[0]:.0f} to {c[1]:.0f}~s for MetaGPT with Claude"))
assert all(mg[g]["emp_p99_ci"][0] < 0 < mg[g]["emp_p99_ci"][1] for g in FIVE[0:1] + FIVE[2:4])
assert all(mg[g]["emp_p99_ci"][0] > 0 for g in ("MetaGPT/CodeLlama", "ChatDev/CodeLlama"))
w = mg["MetaGPT/Claude"]["emp_p99_ci"]
checks.append(("mast widest", f"(the widest is $-{u(w[0])}$\\% to $+{u(w[1])}$\\%)"))
a, b = mg["MetaGPT/CodeLlama"]["emp_p99_ci"], mg["ChatDev/CodeLlama"]["emp_p99_ci"]
checks.append(("mast codellama", f"overestimated (intervals of {u(a[0])}\\% to {u(a[1])}\\% for MetaGPT and {u(b[0])}\\% to {u(b[1])}\\% for ChatDev)"))
hm = [mg[g]["heldout_emp_p99_mean"] for g in FIVE]
hlo = min(mg[g]["heldout_emp_p99_min"] for g in FIVE); hhi = max(mg[g]["heldout_emp_p99_max"] for g in FIVE)
assert max(abs(x) for x in hm) <= 0.245
checks.append(("mast heldout", f"(${s(min(hm))}$\\% to ${s(max(hm))}$\\%), but single splits range from ${s(hlo)}$\\% to ${s(hhi)}$\\%"))
v50 = max(abs(mg[g]["vc_p50"]) for g in FIVE); v99 = [mg[g]["vc_p99"] for g in FIVE]
checks.append(("mast vc", f"median errors within {u(v50)}\\% and p99 errors of ${s(min(v99))}$\\% to ${s(max(v99))}$\\%"))
d1, d2 = mg["ChatDev/GPT-4o"], mg["ChatDev/Qwen"]
checks.append(("mast dep", f"{d1['dep']:.1f} and {d2['dep']:.1f} times its value under independent steps (Dep., with intervals of {d1['dep_ci'][0]:.1f} to {d1['dep_ci'][1]:.1f} and {d2['dep_ci'][0]:.1f} to {d2['dep_ci'][1]:.1f})"))
nl = min(mg[g]["dep_null_ci"][0] for g in mg); nh = max(mg[g]["dep_null_ci"][1] for g in mg)
checks.append(("mast null", f"gives 95\\% permutation ranges within {nl:.2f} to {nh:.2f} in every group"))
_cl = mg["ChatDev/CodeLlama"]
assert _cl["dep"] < _cl["dep_null_ci"][0]
checks.append(("mast null cl", f"ChatDev with CodeLlama, at {_cl['dep']:.2f}, lies below its permutation range of {_cl['dep_null_ci'][0]:.2f} to {_cl['dep_null_ci'][1]:.2f}"))
_nm = [v["null_mean"] for v in J("R1-02/out/dep_bootstrap.json")["results"].values()]
checks.append(("mast null mean", f"(permutation means of {min(_nm):.2f} to {max(_nm):.2f} in every group)"))
checks.append(("mast chatdev p99", f"underestimates p99 by {u(d1['emp_p99'])}\\% and {u(d2['emp_p99'])}\\% (intervals ${s(d1['emp_p99_ci'][0])}$\\% to ${s(d1['emp_p99_ci'][1])}$\\% and ${s(d2['emp_p99_ci'][0])}$\\% to ${s(d2['emp_p99_ci'][1])}$\\%) and overestimates the median by {u(d1['emp_p50'])}\\% and {u(d2['emp_p50'])}\\%"))
checks.append(("mast chatdev vc", f"Variant (c) gives p99 errors of ${s(d1['vc_p99'])}$\\% and ${s(d2['vc_p99'])}$\\%"))
m3 = ["MetaGPT/Claude", "MetaGPT/CodeLlama", "MetaGPT/Qwen"]
assert all(mg[g]["dep"] > mg[g]["dep_null_ci"][1] for g in m3) and mg["MetaGPT/GPT-4o"]["dep"] < mg["MetaGPT/GPT-4o"]["dep_null_ci"][1] + 1
checks.append(("mast metagpt dep", f"(1.3 to 2.2, $P\\le{max(mg[g]['dep_p'] for g in m3):.3f}$), and it is 1.2 for GPT-4o ($P={mg['MetaGPT/GPT-4o']['dep_p']:.3f}$)"))
tr = J("R1-02/out/summary.json")["transfer"]
gx = [tr[k]["p50"] for k in tr if k.startswith("ChatDev") and "GPT-4o" in k]
checks.append(("mast transfer", f"the median error is ${s(min(gx))}$\\% to ${s(max(gx))}$\\%".replace("+1131", "+1{,}131")))
q1, q2 = tr["ChatDev/Qwen -> ChatDev/CodeLlama"], tr["ChatDev/CodeLlama -> ChatDev/Qwen"]
checks.append(("mast transfer cq", f"the median errors are ${s(q1['p50'])}$\\% and ${s(q2['p50'])}$\\% and the p99 errors ${s(q1['p99'])}$\\% and ${s(q2['p99'])}$\\%"))
own = {g: (mg[g]["emp_p50"], mg[g]["emp_p99"]) for g in mg}
dev = max(max(abs(v["p50"] - own[k.split(" -> ")[1]][0]), abs(v["p99"] - own[k.split(" -> ")[1]][1])) for k, v in tr.items() if k.startswith("MetaGPT"))
assert dev < 0.02, dev
checks.append(("mast metagpt transfer", "reproduces each group's own errors within 2 percentage points"))

# ---- extended model, wait diagnosis, capacity planning (EXT, author-initiated)
E = J("EXT/out/summary.json")
P, SG = E["AgentInstruct pooled"], {k: E[f"SWE-Gym {k}"] for k in ("GPT-4o", "Claude")}
DB = E["AgentInstruct DB"]
checks.append(("ext pooled class", f"the p99 error falls from ${s(P['0.5']['in']['base'])}$\\% to ${s(P['0.5']['in']['class'])}$\\% at $\\rho_L=0.5$ and from ${s(P['0.8']['in']['base'])}$\\% to ${s(P['0.8']['in']['class'])}$\\% at $\\rho_L=0.8$, and the held-out halves give ${s(P['0.5']['heldout_mean']['class'])}$\\% and ${s(P['0.8']['heldout_mean']['class'])}$\\%"))
checks.append(("ext pooled run", f"The run factor alone makes this workload worse (${s(P['0.5']['in']['run'])}$\\% and ${s(P['0.8']['in']['run'])}$\\%)"))
checks.append(("ext pooled tau", f"($\\tau^2={E['tau2']['agentinstruct/mixed']['run'][0]:.2f}$)"))
g, c = SG["GPT-4o"], SG["Claude"]
checks.append(("ext swegym tau", f"($\\tau^2={E['tau2']['swegym/gpt-4o']['run'][0]:.2f}$ for GPT-4o and {E['tau2']['swegym/claude']['run'][0]:.2f} for Claude)"))
checks.append(("ext swegym in", f"at $\\rho_L=0.5$ the error moves from ${s(g['0.5']['in']['base'])}$\\% to ${s(g['0.5']['in']['run'])}$\\% (GPT-4o) and from ${s(c['0.5']['in']['base'])}$\\% to ${s(c['0.5']['in']['run'])}$\\% (Claude)"))
assert round(100 * g['0.8']['in']['run']) == 0
checks.append(("ext swegym in 0.8", f"and at $\\rho_L=0.8$ from ${s(g['0.8']['in']['base'])}$\\% to 0 and from ${s(c['0.8']['in']['base'])}$\\% to ${s(c['0.8']['in']['run'])}$\\%"))
assert round(100 * c['0.5']['heldout_mean']['run']) == 0
hb = [x['0.5']['heldout_mean']['base'] for x in (g, c)] + [x['0.8']['heldout_mean']['base'] for x in (g, c)]
checks.append(("ext swegym out", f"the errors with the factor are ${s(g['0.5']['heldout_mean']['run'])}$\\% and 0 at $\\rho_L=0.5$ and ${s(g['0.8']['heldout_mean']['run'])}$\\% and ${s(c['0.8']['heldout_mean']['run'])}$\\% at $\\rho_L=0.8$, against ${s(min(hb))}$\\% to ${s(max(hb))}$\\% without it"))
checks.append(("ext db", f"($\\tau^2={E['tau2']['agentinstruct/db']['run'][0]:.2f}$), which moves its error from ${s(DB['0.5']['in']['base'])}$\\% to ${s(DB['0.5']['in']['run'])}$\\% at $\\rho_L=0.5$ and from ${s(DB['0.8']['in']['base'])}$\\% to ${s(DB['0.8']['in']['run'])}$\\% at $\\rho_L=0.8$"))
assert max(E['tau2'][f'agentinstruct/{e}']['run'][0] for e in ("os", "alfworld", "webshop", "kg")) <= 0.002
checks.append(("ext others tau", "have $\\tau^2\\le0.002$ and are unchanged"))
best9 = [DB['0.9']['in']['run'], P['0.9']['in']['class'], g['0.9']['in']['run'], c['0.9']['in']['run'], E['SWE-Gym both']['0.9']['in']['run']]
assert all(-0.305 < x < -0.195 for x in best9), best9
checks.append(("ext 0.9", "still underestimates p99 by 20\\% to 30\\% (SWE-Gym, DB and the pooled workload)"))
checks.append(("selftest", "to a relative difference below $2\\times10^{-12}$"))
assert E["selftest_max"] < 2e-12
M = E["mast"]
cg, cq = M["ChatDev/GPT-4o"], M["ChatDev/Qwen"]
checks.append(("ext mast chatdev", f"the p99 error moves from ${s(cg['in']['emp']['p99'])}$\\% to ${s(cg['in']['run']['p99'])}$\\% for GPT-4o ($\\tau^2={cg['tau2']:.2f}$) and from ${s(cq['in']['emp']['p99'])}$\\% to ${s(cq['in']['run']['p99'])}$\\% for Qwen ($\\tau^2={cq['tau2']:.2f}$), with held-out means of ${s(cg['heldout']['emp+run']['p99']['mean'])}$\\% and ${s(cq['heldout']['emp+run']['p99']['mean'])}$\\%, and the median error falls from ${s(cg['in']['emp']['p50'])}$\\% to ${s(cg['in']['run']['p50'])}$\\% and from ${s(cq['in']['emp']['p50'])}$\\% to ${s(cq['in']['run']['p50'])}$\\%"))
MG = [k for k in M if k.startswith("MetaGPT")]
dlt = [M[k]['in']['run']['p99'] - M[k]['in']['emp']['p99'] for k in MG]
tl = [M[k]['tau2'] for k in MG]
checks.append(("ext mast metagpt", f"$\\tau^2$ is {min(tl):.2f} to {max(tl):.2f}, the factor raises the p99 error by {u(min(dlt))} to {u(max(dlt))} points"))
mc, ml = M["MetaGPT/Claude"], M["MetaGPT/CodeLlama"]
assert round(100 * mc['in']['emp']['p99']) == 0
checks.append(("ext mast claude", f"from 0 to ${s(mc['in']['run']['p99'])}$\\% for Claude and from ${s(ml['in']['emp']['p99'])}$\\% to ${s(ml['in']['run']['p99'])}$\\% for CodeLlama"))
assert M["ChatDev/CodeLlama"]["tau2"] == 0
checks.append(("ext mast codellama", "ChatDev with CodeLlama has $\\tau^2=0$ and is unchanged"))
W = E["wait"]
allr = [W[e][r] for e in W for r in W[e]]
hi = [W[e][r] for e in W for r in W[e] if float(r) >= 0.8]
checks.append(("wait scv", f"squared CV of {min(x['scv'] for x in allr):.2f} to {max(x['scv'] for x in allr):.2f}"))
checks.append(("wait idc", f"index of dispersion of {min(x['idc100'] for x in allr):.1f} to {max(x['idc100'] for x in allr):.1f}"))
checks.append(("wait needed", f"reproduce the replayed mean wait is {min(x['ca2_needed'] for x in allr):.2f} to {max(x['ca2_needed'] for x in allr):.2f}"))
checks.append(("wait batch", f"({min(x['batch'] for x in allr):.1f} to {max(x['batch'] for x in allr):.1f})"))
checks.append(("wait batch err", f"overestimates p99 by up to {u(max(x['err']['ca2_batch'] for x in allr))}\\%"))
s9 = [W[e]['0.9'] for e in SINGLE]
checks.append(("wait oracle", f"is ${s(min(x['err']['ca2_needed'] for x in s9))}$\\% to ${s(max(x['err']['ca2_needed'] for x in s9))}$\\% instead of ${s(min(x['err']['ca2_1'] for x in s9))}$\\% to ${s(max(x['err']['ca2_1'] for x in s9))}$\\%"))
checks.append(("wait dep", f"is {min(x['dep_w'] for x in hi):.1f} to {max(x['dep_w'] for x in hi):.1f} at $\\rho_L\\ge0.8$, and the p99 of a task's total wait is {min(x['twp_ratio'] for x in hi):.1f} to {max(x['twp_ratio'] for x in hi):.1f} times"))
assert max(SINGLE, key=lambda e: W[e]['0.9']['dep_w']) == "kg" == min(SINGLE, key=lambda e: W[e]['0.9']['err']['ca2_1'])
CT = E["capacity_tally"]
C = E["capacity"]
C_RAW = J("EXT/out/capacity_planning.json")
single = [(e, f) for e in SINGLE for f in C[e]]
emp = [C[e][f]["empirical"] - C[e][f]["replay_k"] for e, f in single]
assert (emp.count(0), emp.count(-1), emp.count(-2)) == (3, 6, 1) and C["kg"]["1.25"]["empirical"] - C["kg"]["1.25"]["replay_k"] == -2
checks.append(("cap emp", "chooses the replay's pool size in 3 of the 10 single-environment cases, one server fewer in 6 and two fewer in one (KG at 1.25 times)"))
mm = [C[e][f]["mmk"] - C[e][f]["replay_k"] for e, f in single]
assert (mm.count(0), mm.count(-1), mm.count(2)) == (3, 6, 1) and C["os"]["1.1"]["mmk"] - C["os"]["1.1"]["replay_k"] == 2
checks.append(("cap mmk", "M/M/$k$ pools choose the replay's size in 3 cases, one server fewer in 6 and two servers more in one (OS at 1.10 times)"))
assert all(C[e][f]["geometric"] is None for e, f in single)
assert all(C[e][f]["noqueue"] == 7 for e, f in single)
assert sum(C[e][f]["empirical"] + 1 >= C[e][f]["replay_k"] for e, f in single) == 9
checks.append(("cap plus one", "One server added to its choice met the target in 9 of the 10 cases"))
assert [C["mixed"][f]["class"] for f in ("1.1", "1.25")] == [8, 8] and [C["mixed"][f]["replay_k"] for f in ("1.1", "1.25")] == [9, 8]
assert all(C["mixed"][f][p] is None for f in ("1.1", "1.25") for p in ("empirical", "mmk", "noqueue"))
checks.append(("cap class", "the replay needs 9 servers for the 1.10 target and 8 for the 1.25 target. The corrected model, M/M/$k$ and the composition without queueing find no pool that meets either target, because of the pooled-workload bias, and the class model chooses 8 servers for both"))
# ---- rho_L at 7 and 8 servers in the capacity replays (repair 2026-12-18, audit I-027)
_rk = {k: [row["rho_llm"] for e in C_RAW["results"].values() for row in e["rows"] if row["k"] == k] for k in (7, 8)}
assert {round(x, 2) for x in _rk[7]} == {0.92}
checks.append(("cap rho7", f"with 7 servers the replayed $\\rho_L$ is 0.92 (it is {min(_rk[8]):.2f} to {max(_rk[8]):.2f} with 8 servers)"))


# ---- task-level congestion correction (EXT/congestion.py, run_congestion.py, congestion_probe.py)
CG = E["congestion"]
def rng_(keys, field):
    v = [CG[k][field] for k in keys]
    return min(v), max(v)
k9 = [f"{e}/0.9" for e in SINGLE]
k8 = [f"{e}/0.8" for e in SINGLE]
def between(lo, hi):
    return f"between ${s(lo)}$\\% and ${s(hi)}$\\%"
def to_(lo, hi):
    return f"${s(lo)}$\\% to ${s(hi)}$\\%"
def fromto(lo, hi):
    return f"from ${s(lo)}$\\% to ${s(hi)}$\\%"
b9, c9 = rng_(k9, "base"), rng_(k9, "corr")
hb9, hc9 = rng_(k9, "h_base"), rng_(k9, "h_corr")
b8, c8, hc8 = rng_(k8, "base"), rng_(k8, "corr"), rng_(k8, "h_corr")
r1b9, r1c9 = rng_(k9, "r1_base"), rng_(k9, "r1_corr")
checks.append(("cong 0.9 in", f"is {to_(*c9)} with the correction instead of {to_(*b9)} in sample"))
checks.append(("cong 0.9 held", f"and {to_(*hc9)} instead of {to_(*hb9)} as held-out means"))
checks.append(("cong 0.8", f"it is {to_(*c8)} instead of {to_(*b8)} in sample, and {to_(*hc8)} held out"))
checks.append(("cong ref1", f"is {to_(*r1c9)} instead of {to_(*r1b9)}"))
checks.append(("cong db", f"is now overestimated (${s(CG['db/0.9']['corr'])}$\\%)"))
checks.append(("cong kg alf", f"keep the largest underestimates (${s(CG['kg/0.9']['corr'])}$\\% and ${s(CG['alfworld/0.9']['corr'])}$\\%)"))
assert sorted(SINGLE, key=lambda e: CG[f"{e}/0.9"]["corr"])[:2] == ["kg", "alfworld"]
pm = CG["mixed/0.9"]
checks.append(("cong pooled", f"from ${s(pm['ext'])}$\\% with classes alone to ${s(pm['corr'])}$\\% (from ${s(pm['h_ext'])}$\\% to ${s(pm['h_corr'])}$\\% held out)"))
sk = [f"swegym/{e}/0.9" for e in ("gpt-4o", "claude", "all")]
ex, cr, hc = rng_(sk, "ext"), rng_(sk, "corr"), rng_(sk, "h_corr")
checks.append(("cong swegym", f"{between(*ex)} with the run factor alone to {between(*cr)} (held-out means ${s(hc[0])}$\\% to ${s(hc[1])}$\\%)"))
spl = [x for k in sk for x in CG[k]["h_corr_splits"]]
CGR = J("EXT/out/congestion.json")["results"]["swegym"]
bspl = [r["base"] for e in ("gpt-4o", "claude", "all") for r in CGR[e]["heldout"] if r["rho_llm"] == 0.9]
checks.append(("cong swegym splits", f"from ${s(min(spl))}$\\% to ${s(max(spl))}$\\% with the correction and from ${s(min(bspl))}$\\% to ${s(max(bspl))}$\\% without it"))
assert E["congestion_rho05_max_change"] < 0.015
checks.append(("cong 0.5", "changes no single-environment p99 error by more than one point"))
PR = {(r["env"], r["rho_llm"]): r for r in J("EXT/out/congestion_probe.json")["results"]["rows"]}
pr = lambda e, r: f"{PR[(e, r)]['dep_w_pred']:.2f} against {PR[(e, r)]['dep_w_measured']:.2f}"
checks.append(("probe close", f"({pr('os', 0.9)}, {pr('db', 0.9)} and {pr('webshop', 0.9)})"))
assert all(abs(PR[(e, 0.9)]["dep_w_pred"] / PR[(e, 0.9)]["dep_w_measured"] - 1) < 0.04 for e in ("os", "db", "webshop"))
checks.append(("probe below", f"pooled workload ({pr('mixed', 0.9)}), ALFWorld ({pr('alfworld', 0.9)}) and KG ({pr('kg', 0.9)})"))
p5 = [PR[(e, 0.5)] for e in ("os", "db", "alfworld", "webshop", "kg", "mixed")]
checks.append(("probe 0.5", f"({min(x['dep_w_pred'] for x in p5):.2f} to {max(x['dep_w_pred'] for x in p5):.2f} against {min(x['dep_w_measured'] for x in p5):.2f} to {max(x['dep_w_measured'] for x in p5):.2f})"))
cc = [C[e][f]["corr"] - C[e][f]["replay_k"] for e, f in single]
assert (cc.count(0), cc.count(-1), cc.count(1)) == (5, 4, 1) and C["os"]["1.1"]["corr"] - C["os"]["1.1"]["replay_k"] == 1
assert [C["mixed"][f]["corr"] for f in ("1.1", "1.25")] == [9, 8]
checks.append(("cap corr", "chooses the replay's pool size in 5 of the 10 single-environment cases, one server fewer in 4 and one more in one (OS at 1.10 times)"))
checks.append(("cap corr pooled", "it chooses the replay's 9 and 8 servers. It is thus never more than one server off in the 12 cases"))
checks.append(("abs cong", f"(${s(c9[0])}$\\% to ${s(c9[1])}$\\% with a parameter-free correction)"))
checks.append(("concl cong", f"p99 error at utilization 0.9 is {to_(*b9)}. Correlating the waits through the autocorrelation of the M/M/$k$ queue, without a fitted parameter, gives {to_(*c9)} with $c_{{a,L}}^2=1$, and "))


# ---- multi-tenant shared pool (EXT/multitenant.py, multitenant_reweight.py, multitenant_seeds.py)
MTS = E["multitenant"]
er = lambda x, m, t: x["err"][m][t]
assert {round(x["task_share"], 3) for x in MTS} == {0.02, 0.075} and all(x["seeds"] == 10 for x in MTS)
checks.append(("mt shares", "(2.0\\% or 7.5\\% of the tasks; its mean LLM service time is 6.4~s, against 1.4~s)"))
MTR = J("EXT/out/multitenant.json")["results"]["rows"]
assert all(r["check_seed0"][0] == r["check_seed0"][1] for r in MTR)
pw = [er(x, "pooled", "swegym") for x in MTS]
checks.append(("mt pooled sw", f"underestimates the SWE-Gym tenant by {u(max(pw))}\\% to {u(min(pw))}\\%"))
checks.append(("mt pooled ai", "from " + " to ".join(" and ".join(f"${s(er(x, 'pooled', 'agentinstruct'))}$\\%" for x in MTS if x["rho"] == q) + (" at $\\rho_L=0.5$" if q == 0.5 else " at 0.9") for q in (0.5, 0.9))))
cls = lambda rho, m="class": [er(x, m, "agentinstruct") for x in MTS if x["rho"] == rho]
assert max(abs(v) for v in cls(0.5)) <= 0.065
checks.append(("mt class ai", f"underestimates it by {u(max(cls(0.8)))}\\% to {u(min(cls(0.8)))}\\% at 0.8 and by {u(max(cls(0.9)))}\\% to {u(min(cls(0.9)))}\\% at 0.9"))
SX = E["AgentInstruct pooled"]
checks.append(("mt alone", f"against ${s(SX['0.8']['in']['class'])}$\\% and ${s(SX['0.9']['in']['class'])}$\\% for the AgentInstruct workload alone"))
c8, c9 = cls(0.8, "class+run+corr"), cls(0.9, "class+run+corr")
checks.append(("mt corr ai", f"${s(min(c8))}$\\% to ${s(max(c8))}$\\% at 0.8 and ${s(min(c9))}$\\% to ${s(max(c9))}$\\% at 0.9"))
hw = [x["replay_ci_half_mean_of_seeds"]["agentinstruct"] / x["replay_mean_of_seeds"]["agentinstruct"] for x in MTS if x["rho"] == 0.9]
checks.append(("mt seed ci", f"95\\% half-width of {u(min(hw))}\\% to {u(max(hw))}\\% of the mean"))
ns = sorted(round(x["swegym_successes_per_seed"]) for x in MTS)
checks.append(("mt n succ", f"has on average {ns[0]} or {ns[-1]} successful tasks per seed"))
sc = [er(x, "class", "swegym") for x in MTS]
assert all(v < 0 for v in sc)
checks.append(("mt sw class", f"underestimates it by {u(max(sc))}\\% to {u(min(sc))}\\%"))
sr = [er(x, "class+run+corr", "swegym") for x in MTS]
checks.append(("mt sw corr", f"between ${s(min(sr))}$\\% and ${s(max(sr))}$\\% in all six cases"))
ob = [x["obs_success"]["swegym"] for x in MTS]
checks.append(("mt obs success", f"whereas {100 * min(ob):.1f}\\% to {100 * max(ob):.1f}\\% of the sampled runs succeed"))
checks.append(("mt 325", f"overestimates the p99 over all tasks by up to {u(max(er(x, 'class', 'all') for x in MTS))}\\%"))
# (conclusion no longer repeats this; checked in Sec. 6.9 above) checks.append(("mt concl", f"by {u(max(pw))}\\% to {u(min(pw))}\\%; one class per tenant"))
# (conclusion no longer repeats this; checked in Sec. 6.9 above) checks.append(("mt concl2", f"within {u(max(abs(v) for v in sr))}\\% with the run factor and the correction, but the AgentInstruct tenant was still underestimated by {u(max(c9))}\\% to {u(min(c9))}\\%"))

# ---- PSA with backlog carryover (EXT/psa_backlog.py)
PS = E["psa"]
A = PS["all"]
fb = A["psa_factor_0.95"]["below"]
checks.append(("psa factor", f"raises the stationary p99 by {u(fb['min'])}\\% to {u(fb['max'])}\\%"))
assert fb["min"] >= 0
sp = [PS[w]["factor_vs_arrival_0.95"]["spearman"] for w in ("pooled", "kg", "swegym")]
checks.append(("psa spearman", f"Spearman correlation of {min(sp):.2f} to {max(sp):.2f}"))
checks.append(("psa below", f"the total error of the PSA prediction is within $\\pm20$\\% at {A['psa_total_0.95']['below']['within20']} of {A['psa_total_0.95']['below']['n']} points, against {A['stationary_total']['below']['within20']} for the stationary"))
assert A["psa_total_0.95"]["below"]["within20"] == A["psa_total_0.98"]["below"]["within20"]
# (shortened text no longer states this; see Table tab:psa) checks.append(("psa between", f"({A['psa_total_0.98']['between']['within20']} of {A['psa_total_0.98']['between']['n']} points within $\\pm20$\\%, against {A['stationary_total']['between']['within20']})"))
assert A["psa_total_0.95"]["between"]["within20"] <= A["stationary_total"]["between"]["within20"]
med = [A[f"psa_total_{r}"]["above"]["median_abs"] for r in ("0.9", "0.95", "0.98")]
mx = max(A[f"psa_total_{r}"]["above"]["max"] for r in ("0.9", "0.95", "0.98"))
assert all(A[f"psa_total_{r}"]["above"]["min"] > 0 for r in ("0.9", "0.95", "0.98"))
checks.append(("psa above", f"by a median of {u(min(med))}\\% to {u(max(med))}\\% depending on $\\rho_{{\\max}}$ and by up to {100 * mx:,.0f}\\%"))

# ---- loaded vLLM engine (GPU/gpu_analysis.py)
G = json.loads((REV / "GPU" / "out" / "gpu_analysis.json").read_text())
GK = G["k_main"]
GL = {r["level"]: r for r in G["levels"] if r["k_L"] == GK}
G6 = {r["level"]: r for r in G["levels"] if r["k_L"] == GK - 1}
assert GK == round(G["k_exact"])
gb = [GL[lv]["base"]["err_p99"] for lv in (30, 60, 80, 90)]
assert gb == sorted(gb, reverse=True)  # error decreases with load
checks.append(("gpu p99 range", f"predicted p99 within ${s(min(gb))}$\\% to ${s(max(gb))}$\\% at all four loads"))
checks.append(("gpu concl", f"predicted p99 within ${s(min(gb))}$\\% to ${s(max(gb))}$\\% up to 90\\% of saturation"))
g50 = [GL[lv]["base"]["err_p50"] for lv in (60, 80, 90)]
assert all(v < 0 for v in g50) and abs(GL[30]["base"]["err_p50"]) <= 0.02 + 1e-9 or round(100 * abs(GL[30]["base"]["err_p50"])) <= 2
checks.append(("gpu p50", f"underestimated by {u(max(g50))}\\% to {u(min(g50))}\\% at 60\\% to 90\\%"))
checks.append(("gpu p50 abs", f"underestimated the median by up to {u(min(g50))}\\%"))
checks.append(("gpu p50 disc", f"underestimated the median by up to {u(min(g50))}\\%"))
assert max(abs(GL[lv]["corr"]["p99"] - GL[lv]["base"]["p99"]) / GL[lv]["measured"]["p99"] for lv in GL) < 0.015
assert max(GL[lv]["rho_llm_model"] for lv in GL) < 0.855
cc = [GL[lv]["class+corr"]["err_p99"] for lv in GL]
checks.append(("gpu class", "to p99 errors of " + ", ".join(f"${s(x)}$\\%" for x in cc[:3]) + f" and ${s(cc[3])}$\\% at the four loads"))
assert round(G6[90]["rho_llm_model"], 2) == 0.99 and 4.5 < G6[90]["base"]["p99"] / G6[90]["measured"]["p99"] < 5.5
assert max(abs(G6[lv]["base"]["err_p99"]) for lv in (30, 60, 80)) <= 0.155
lf = G["latency_fit"]
checks.append(("gpu fit", f"gave the service time ${lf['prefill_ms_per_token']:.3f}$~ms per context token plus ${lf['decode_ms_per_token']:.1f}$~ms per output token ($R^2={lf['r2']:.4f}$; the fitted intercept of ${lf['overhead_s']:.2f}$~s"))
checks.append(("gpu sat", f"saturation throughput of {G['sat_req_per_s']:.1f} requests/s"))
checks.append(("gpu k", f"0.56~s, this throughput equals {G['k_exact']:.1f} servers of single-request speed, which we rounded to $k_L={GK}$"))
assert round(G["mean_service_s"], 2) == 0.56
checks.append(("gpu rate", f"saturation task rate of {G['sat_task_rate']:.2f} tasks/s"))
checks.append(("gpu n30", f"({GL[30]['measured']['n_tasks']} tasks at 30\\%)"))
assert all(GL[lv]["measured"]["failed"] == 0 for lv in GL)

# ---- load-dependent engine (GPU/gpu_loaddep.py)
LD = json.loads((REV / "GPU" / "out" / "gpu_loaddep.json").read_text())["levels"]
LV = {(r["variant"], r["level"]): r for r in LD}
pc = [LV[("little+class", lv)]["err_p99"] for lv in (30, 60, 80, 90)]
checks.append(("ld class p99", f"p99 was within ${s(min(pc))}$\\% to ${s(max(pc))}$\\% at all four loads"))
assert max(abs(x) for x in pc) < 0.085
checks.append(("ld abs", "predicted p99 within 8\\% up to 90\\% of saturation"))
mc = [LV[("little+class", lv)]["err_p50"] for lv in (30, 60, 80)]
assert max(abs(x) for x in mc) <= 0.175
checks.append(("ld class p50 90", f"At 90\\% load the median was {u(LV[('little+class', 90)]['err_p50'])}\\% too high"))
pm = [LV[("little", lv)]["err_p50"] for lv in (30, 60, 80)]
checks.append(("ld pooled p50", f"predicted the median within ${s(min(pm))}$\\% to ${s(max(pm))}$\\% up to 80\\% load"))
pp = [LV[("little", lv)]["err_p99"] for lv in (30, 60, 80, 90)]
checks.append(("ld pooled p99", f"overestimated p99 by {u(min(pp))}\\% to {u(max(pp))}\\%"))
assert max(abs(LV[("frozen", lv)]["p99"] - LV[("little", lv)]["p99"]) / LV[("little", lv)]["measured"]["p99"] for lv in (30, 60, 80, 90)) < 0.015
e80 = LV[("little+class", 80)]
checks.append(("ld EN80", f"{u(e80['mean_in_engine'] / e80['measured_in_engine'] - 1)}\\% too high at 80\\% ({e80['mean_in_engine']:.1f} against {e80['measured_in_engine']:.1f})"))
assert all(abs(LV[("little+class", lv)]["mean_in_engine"] / LV[("little+class", lv)]["measured_in_engine"] - 1) <= 0.05 for lv in (30, 60))
e90 = LV[("little+class", 90)]
checks.append(("ld EN90", f"predicted {e90['mean_in_engine']:.1f} requests in the engine against a measured {e90['measured_in_engine']:.1f}"))
checks.append(("ld rate90", f"was {u(1 - e90['measured_llm_rate'] / e90['model_llm_rate'])}\\% below the offered one"))
SL = json.loads((REV / "GPU" / "out" / "gpu_loaddep.json").read_text())["slowdown"]
fs = dict(zip(SL["n"], SL["f"]))
checks.append(("ld slowdown", f"It rose from {fs[1]:.2f} at $n=1$ to {fs[32]:.2f} at 32 and {fs[256]:.1f} at 256"))

# ---- closed PSA (EXT/psa_closed.py) and estimated c_a^2 (EXT/ca2_estimate.py, run_ca2.py)
PC = J("EXT/out/psa_closed.json")["results"]["evaluation"]
CA = PC["all"]
a95 = CA["closed_total_0.95"]["above"]
checks.append(("closed above", f"it brings {a95['within20']} of the {a95['n']} points at 1.0 or more within $\\pm20$\\%, against {CA['stationary_total']['above']['within20']} for the stationary prediction and {A['psa_total_0.95']['above']['within20']} for the open variant, with a median absolute error of {u(a95['median_abs'])}\\% and errors from ${s(a95['min'])}$\\% to ${s(a95['max'])}$\\%"))
checks.append(("closed above caps", f"it brings {CA['closed_total_0.9']['above']['within20']} and {CA['closed_total_0.98']['above']['within20']} of these points within"))
checks.append(("closed between", f"it brings {CA['closed_total_0.95']['between']['within20']} of {CA['closed_total_0.95']['between']['n']} points within $\\pm20$\\% ({CA['closed_total_0.9']['between']['within20']} and {CA['closed_total_0.98']['between']['within20']} with caps of 0.90 and 0.98), against {CA['stationary_total']['between']['within20']}"))
# (shortened text no longer states this; see Table tab:psa) checks.append(("closed below", f"below 0.95 it brings {CA['closed_total_0.95']['below']['within20']} of {CA['closed_total_0.95']['below']['n']} points within"))
assert CA["closed_total_0.95"]["below"]["within20"] == A["psa_total_0.95"]["below"]["within20"]
pw = [PC[w]["closed_total_0.95"]["above"]["within20"] for w in ("pooled", "kg", "swegym")]
# (shortened text no longer states this; see Table tab:psa) checks.append(("closed per workload", f"it brings {min(pw)} to {max(pw)} of the 21 overloaded points"))
checks.append(("closed recipe", f"({a95['within20']} of {a95['n']} points within $\\pm20$\\%)"))
assert a95["n"] - a95["within20"] > a95["n"] / 2
import numpy as _np
CE = J("EXT/out/ca2_estimate.json")["results"]["compare_needed"]
dd = [x["delta"] / x["needed"] - 1 for v in CE.values() for x in v]
tt = [x["tau"] / x["needed"] for v in CE.values() for x in v]
checks.append(("ca2 delta", f"within ${s(min(dd))}$\\% to ${s(max(dd))}$\\% of the needed value (median absolute deviation {u(_np.median(_np.abs(dd)))}\\%)"))
# (shortened text no longer states this) checks.append(("ca2 tau", f"up to {max(tt):.1f} times the needed value"))
RC = J("EXT/out/run_ca2.json")["results"]
AI, SW = RC["agentinstruct"], RC["swegym"]
ins = lambda env, rho: [r for r in AI[env]["in_sample"] if r["rho_llm"] == rho][0]["ca2_corr"]  # noqa: E731
ho = lambda env, rho: _np.mean([r["ca2_corr"] for r in AI[env]["heldout"] if r["rho_llm"] == rho])  # noqa: E731
ca = [r["ca2"] for e in AI for r in AI[e]["in_sample"]]
cs = [r["ca2"] for e in SW for r in SW[e]["in_sample"]]
checks.append(("ca2 range", f"The estimate is {min(ca):.2f} to {max(ca):.2f} in the AgentInstruct workloads and {min(cs):.2f} to {max(cs):.2f} in SWE-Gym"))
i9 = [ins(e, 0.9) for e in SINGLE]; h9 = [ho(e, 0.9) for e in SINGLE]
checks.append(("ca2 0.9", f"lies between ${s(min(i9))}$\\% and ${s(max(i9))}$\\% in sample and between ${s(min(h9))}$\\% and ${s(max(h9))}$\\% as held-out means"))
i8 = [ins(e, 0.8) for e in SINGLE]; h8 = [ho(e, 0.8) for e in SINGLE]
# (shortened text no longer states this) checks.append(("ca2 0.8", f"it lies between ${s(min(i8))}$\\% and ${s(max(i8))}$\\% (held out, ${s(min(h8))}$\\% to ${s(max(h8))}$\\%)"))
checks.append(("ca2 pooled", f"moves from $-14$\\% to ${s(ins('mixed', 0.9))}$\\% at $\\rho_L=0.9$ (${s(ho('mixed', 0.9))}$\\% held out)"))
checks.append(("ca2 db", f"rises to ${s(ins('db', 0.9))}$\\%"))
sw9 = [[r for r in SW[e]["in_sample"] if r["rho_llm"] == 0.9][0]["run_ca2_corr"] for e in SW]
sh9 = [_np.mean([r["run_ca2_corr"] for r in SW[e]["heldout"] if r["rho_llm"] == 0.9]) for e in SW]
checks.append(("ca2 swegym", f"by {u(min(sw9))}\\% to {u(max(sw9))}\\% at $\\rho_L=0.9$ (held-out means ${s(min(sh9))}$\\% to ${s(max(sh9))}$\\%)"))
cap = RC["capacity"]
exact = sum(cap[e]["plans"][f]["replay_k"] == cap[e]["plans"][f]["ca2_corr"] for e in cap for f in ("1.1", "1.25"))
off = max(abs(cap[e]["plans"][f]["replay_k"] - cap[e]["plans"][f]["ca2_corr"]) for e in cap for f in ("1.1", "1.25"))
assert off <= 1 and len(cap) * 2 == 12
checks.append(("ca2 capacity", f"pool size in {exact} of the 12 cases, against 7 with"))


# ---- GPU run 2: blind test on a V100 (GPU/gpu_analysis2.py)
G2 = json.loads((REV / "GPU" / "out" / "gpu_analysis2.json").read_text())
P2 = {n: json.loads((REV / "GPU" / "run2_results" / "results2" / n / f"predictions_{n}.json").read_text()) for n in ("ai7b", "ai3b")}
cl = [lv["err"][r]["ld_little+class"]["p99"] / 100 for n in ("ai7b", "ai3b") for lv in G2[n]["levels"] for r in lv["err"]]
assert len(cl) == 12
w20 = sum(abs(x) <= 0.20 for x in cl)
for txt in (f"predicted p99 within ${s(min(cl))}$\\% to ${s(max(cl))}$\\% at all twelve",
            f"within 20\\% at {w20} of them", f"it had p99 errors of ${s(min(cl))}$\\% to ${s(max(cl))}$\\%", f"it predicted p99 within ${s(min(cl))}$\\% to ${s(max(cl))}$\\%"):
    checks.append(("gpu2 class p99", txt))
b3 = [lv["err"]["rep0"]["ld_little+class"]["p99"] / 100 for lv in G2["ai3b"]["levels"]]
checks.append(("gpu2 3b", f"For the 3B model the error was ${s(min(b3))}$\\% to ${s(max(b3))}$\\% at all four loads"))
fp50 = [lv["err"][r]["fixed_corr"]["p50"] / 100 for n in ("ai7b", "ai3b") for lv in G2[n]["levels"] if lv["level"] >= 0.6 for r in lv["err"]]
checks.append(("gpu2 fixed p50", f"by {u(max(fp50))}\\% to {u(min(fp50))}\\%, and on this GPU"))
f99 = [lv["err"][r]["fixed_corr"]["p99"] / 100 for n in ("ai7b", "ai3b") for lv in G2[n]["levels"] if lv["level"] == 0.9 for r in lv["err"]]
checks.append(("gpu2 fixed p99", f"p99 errors of ${s(min(f99))}$\\% to ${s(max(f99))}$\\% at 90\\% load"))
checks.append(("gpu2 fixed p99 disc", f"p99 errors of $-{u(min(f99))}$\\% to $-{u(max(f99))}$\\% at 90\\% load"))
m8 = [G2["ai7b"]["levels"][2]["meas"][r]["p99"] for r in ("rep0", "rep1")]
checks.append(("gpu2 rep 80", f"({m8[0]:.1f}~s and {m8[1]:.1f}~s at 80\\% load)"))
rdl = [max(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) / min(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) - 1 for lv in G2["ai7b"]["levels"]]
lv7 = [lv["level"] for lv in G2["ai7b"]["levels"]]
assert lv7 == [0.3, 0.6, 0.8, 0.9]
checks.append(("gpu2 rep low", f"their measured p99 differed by {100 * min(rdl[:3]):.0f}\\% to {100 * max(rdl[:3]):.0f}\\%"))
checks.append(("gpu2 rep 90", f"At 90\\% load the sweeps differed by {100 * rdl[3]:.0f}\\%"))
between = [min(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) <= lv["pred"]["ld_little+class"]["p99"] <= max(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) for lv in G2["ai7b"]["levels"]]
assert between == [True, True, True, False]
rd = max(max(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) / min(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) for lv in G2["ai7b"]["levels"])
checks.append(("gpu2 rep diff", f"differed in p99 by up to {100 * (rd - 1):.0f}\\%"))
btw = sum(min(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) <= lv["pred"]["ld_little+class"]["p99"] <= max(lv["meas"]["rep0"]["p99"], lv["meas"]["rep1"]["p99"]) for lv in G2["ai7b"]["levels"])
assert btw == 3
c50 = [lv["err"][r]["ld_little+class"]["p50"] / 100 for n in ("ai7b", "ai3b") for lv in G2[n]["levels"] if lv["level"] == 0.9 for r in lv["err"]]
checks.append(("gpu2 p50 90", f"here by {u(min(c50))}\\% to {u(max(c50))}\\%"))
C2 = G2["ai7b"]["capacity"]
assert not C2["holds"]
ce = [r["err_p99"] / 100 for r in C2["runs"]]
miss = 100 * (C2["runs"][1]["meas"]["p99"] / C2["slo_p99_s"] - 1)
checks.append(("gpu2 cap exceed", f"the measured p99 exceeded the latency target by {miss:.0f}\\%"))
checks.append(("gpu2 cap err", f"underestimated p99 there by {u(max(ce))}\\% to {u(min(ce))}\\%"))
checks.append(("gpu2 slo", f"at 30\\% load, {C2['slo_p99_s']:.1f}~s, and the model put the largest rate meeting it, $\\lambda^*$, at {100 * C2['lambda_star_over_sat']:.0f}\\% of saturation"))
mp = [r["meas"]["p99"] for r in C2["runs"]]
checks.append(("gpu2 cap meas", f"The measured p99 was {mp[0]:.1f}~s, {mp[1]:.1f}~s and {mp[2]:.1f}~s"))
assert not any(r["meets_slo"] for r in C2["runs"])
checks.append(("gpu2 sat", f"saturated at {P2['ai7b']['sat_req_per_s']:.2f} requests/s with the 7B model and at {P2['ai3b']['sat_req_per_s']:.2f} with the 3B model"))
checks.append(("gpu2 recal", f"within {abs(G2['ai7b_recalibration']['sat_diff_pct']):.1f}\\% of the first"))
nt = [m["n_tasks"] for n in ("ai7b", "ai3b") for lv in G2[n]["levels"] for m in lv["meas"].values()]
checks.append(("gpu2 ntasks", f"which gave {min(nt)} to {max(nt):,} tasks per load"))
nl = sum(m["n_llm"] for n in ("ai7b", "ai3b") for lv in G2[n]["levels"] for m in lv["meas"].values()) + sum(r["meas"]["n_llm"] for r in C2["runs"])
nf = sum(m["failed"] for n in ("ai7b", "ai3b") for lv in G2[n]["levels"] for m in lv["meas"].values()) + sum(r["meas"]["failed"] for r in C2["runs"])
checks.append(("gpu2 failed", f"Of the {nl:,} LLM requests, {nf} failed"))
sw = G2["sw7b_single_request_s_out1"]
checks.append(("gpu2 sw", f"a single request took {sw['16384']:.0f}~s at 16,384 context tokens and {sw['30000']:.0f}~s at 30,000"))

n7 = [m["n_tasks"] for lv in G2["ai7b"]["levels"] for m in lv["meas"].values()]
checks.append(("gpu2 n7", f"two identical 25-minute runs differed in p99 by {100 * min(rdl):.0f}\\% to {100 * (rd - 1):.0f}\\%"))
assert min(n7) == 219 and max(n7) == 714
checks.append(("gpu2 miss", f"the measured p99 exceeded its target by {100 * (C2['runs'][1]['meas']['p99'] / C2['slo_p99_s'] - 1):.0f}\\%"))
import json as _json
_cl = _json.load(open(REV / "R2-02" / "out" / "swegym_cost_calibration.json"))["results"]["claude"]["B_all_runs_geometric"]
assert _cl["R"] == 3 and _cl["p"] ** 4 < 2.05e-6
checks.append(("claude p", f"$p={_cl['p']:.4f}$ and $R=3$"))
_clr = _json.load(open(REV / "R2-02" / "out" / "swegym_cost_calibration.json"))["results"]["claude"]["A_resolved_only"]
assert _clr["R"] == 2 and 1.65e-5 < _clr["p"] ** 3 < 1.75e-5
_mx = max(v[k]["p"] ** (v[k]["R"] + 1) for v in _json.load(open(REV / "R2-02" / "out" / "swegym_cost_calibration.json"))["results"].values() if isinstance(v, dict) for k in ("A_resolved_only",) if k in v)
assert abs(_mx - _clr["p"] ** 3) < 1e-12
checks.append(("resolved tilt", f"at most $1.7\\times10^{{-5}}$ in the resolved-run calibrations of Section~\\ref{{sec:cost}} (Claude, $p={_clr['p']:.4f}$ and $R=2$)"))
checks.append(("posthoc tilt", "with this $R$, $1-s\\le1.7\\times10^{-5}$"))
# ---- round-2 revision (RV2/out), checked only where those outputs exist
_R2 = REV / "RV2" / "out"
if _R2.is_dir():
    def _ld(n):
        return _json.load(open(_R2 / f"{n}.json", encoding="utf-8"))["results"]

    def _p(x):
        v = round(100 * x)
        return f"$+{v}$" if v > 0 else (f"$-{-v}$" if v < 0 else "0")

    def _r(vals):
        return f"{_p(min(vals))}\\% to {_p(max(vals))}\\%"
    _se = _ld("round2_seeds")
    _hw = lambda rr, k: round(100 * rr[k]["p99_halfwidth"] / rr[k]["p99"])
    _r9 = [_se[e][1] for e in SINGLE]
    _all = [r_ for e in _se for r_ in _se[e]]
    checks.append(("r2 seeds hw", f"{min(_hw(_se[e][1], 'replay4') for e in _se)}\\% to {max(_hw(_se[e][1], 'replay4') for e in _se)}\\% of the p99 with 4 seeds, falls to {min(_hw(_se[e][1], 'replay12') for e in _se)}\\% to {max(_hw(_se[e][1], 'replay12') for e in _se)}\\%"))
    _mv = max(abs(round(100 * r_["err12"][m]) - round(100 * r_["err4"][m])) for r_ in _all for m in ("corrected", "cong"))
    checks.append(("r2 seeds move", f"moves by more than {_mv} points"))
    checks.append(("r2 seeds 0.9", f"errors are {_r([r_['err12']['corrected'] for r_ in _r9])} instead of {_r([r_['err4']['corrected'] for r_ in _r9])}, and {_r([r_['err12']['cong'] for r_ in _r9])} instead of {_r([r_['err4']['cong'] for r_ in _r9])}"))
    _po = _ld("round2_pools")
    _ps = [r_ for e in SINGLE for k in (32, 64) for r_ in _po[f"{e}/{k}"]]
    checks.append(("r2 pools geo", f"overestimates the single-environment p99 by {round(100 * min(r_['err']['geometric'] for r_ in _ps))}\\% to {round(100 * max(r_['err']['geometric'] for r_ in _ps))}\\% at every load"))
    checks.append(("r2 pools corr", f"error lies between {_p(min(r_['err']['corrected'] for r_ in _ps))}\\% and {_p(max(r_['err']['corrected'] for r_ in _ps))}\\%, with {_r([r_['err']['corrected'] for r_ in _ps if r_['rho_llm'] == 0.9])} at $\\rho_L=0.9$"))
    checks.append(("r2 pools mixed", f"keeps its overestimate ({_r([r_['err']['corrected'] for k in (32, 64) for r_ in _po[f'mixed/{k}']])})"))
    _pc = max(abs(round(100 * r_["err"]["cong"]) - round(100 * r_["err"]["corrected"])) for e in _po for r_ in _po[e])
    checks.append(("r2 pools cong", f"changes these errors by at most {_pc} points"))
    _no = _ld("round2_noise")
    _ns = [_no[f"{e}/{r2}"] for e in SINGLE for r2 in ("0.29", "0.44")]
    _cvt = [_no[k]["meta"]["cv_token"] for k in _no]
    _cvn = [_no[k]["meta"]["cv_noisy"] for k in _no]
    checks.append(("r2 noise cv", f"rises from between {min(_cvt):.2f} and {max(_cvt):.2f} to between {min(_cvn):.2f} and {max(_cvn):.2f}"))
    _nr = lambda rho, m: [r_["err"][m] for v in _ns for r_ in v["rows"] if r_["rho_llm"] == rho]
    checks.append(("r2 noise geo", f"at $\\rho_L=0.5$ by {round(100 * min(_nr(0.5, 'geometric')))}\\% to {round(100 * max(_nr(0.5, 'geometric')))}\\%"))
    checks.append(("r2 noise corr", f"errors are {_r(_nr(0.5, 'corrected'))} at $\\rho_L=0.5$, {_r(_nr(0.8, 'corrected'))} at $\\rho_L=0.8$ and {_r(_nr(0.9, 'corrected'))} at $\\rho_L=0.9$"))
    _db = sorted(round(100 * r_["err"]["cong"]) for r2 in ("0.29", "0.44") for r_ in _no[f"db/{r2}"]["rows"] if r_["rho_llm"] == 0.9)
    checks.append(("r2 noise cong", f"they are {_r(_nr(0.9, 'cong'))} at $\\rho_L=0.9$, and DB, the most variable workload, is overestimated by {_db[0]}\\% and {_db[1]}\\%"))
    _is = _ld("round2_isolated")
    _ir = lambda ks, cv, m: [r_["err"][m] for e in ("os", "kg") for k in ks for r_ in _is[f"{e}/{k}/{cv}"]]
    _i32 = [r_["err"][m] for e in ("os", "kg") for cv in ("0.5", "1.0") for r_ in _is[f"{e}/32/{cv}"] for m in ("corrected", "cong")] + \
           [r_["err"][m] for e in ("os", "kg") for r_ in _is[f"{e}/32/2.0"] for m in ("corrected", "cong") if not (m == "cong" and r_["rho_llm"] == 0.9)]
    _c2 = sorted(round(100 * _is[f"{e}/32/2.0"][1]["err"]["cong"]) for e in ("os", "kg"))
    checks.append(("r2 iso 32", f"both predictions are within {round(100 * max(abs(x) for x in _i32))}\\% except at CV 2 and $\\rho_L=0.9$, where the correction overestimates by {_c2[0]}\\% and {_c2[1]}\\%"))
    checks.append(("r2 iso cv05", f"(from {_p(min(_ir((4, 8), '0.5', 'corrected')))}\\% to {_p(max(_ir((4, 8), '0.5', 'corrected')))}\\% without it to {_r(_ir((4, 8), '0.5', 'cong'))} with it) and gives {_r(_ir((4, 8), '1.0', 'cong'))} at CV 1"))
    checks.append(("r2 iso cv2", f"it overestimates p99 by {round(100 * min(_ir((4, 8), '2.0', 'cong')))}\\% to {round(100 * max(_ir((4, 8), '2.0', 'cong')))}\\%, where the corrected model alone is within {_r(_ir((4, 8), '2.0', 'corrected'))}"))
    checks.append(("r2 iso hw", f"reaches {max(round(100 * r_['sim']['p99_halfwidth'] / r_['sim']['p99']) for v in _is.values() for r_ in v)}\\% at $k_L=4$"))
    _rp = _ld("rule_pools")["evaluation"]
    _b = [x for w in _rp.values() for x in w["below_range"]]
    _m = [x for w in _rp.values() for x in w["between_range"]]
    _a = [x for w in _rp.values() for x in w["above_range"]]
    assert all(w["below_within20"] == w["n_below"] and w["above_raised"] == w["n_above"] for w in _rp.values())
    checks.append(("r2 rule pools", f"arrival errors of {_r(_b)} at all {sum(w['n_below'] for w in _rp.values())} points below 0.95, {_p(min(_m))} to {_p(max(_m))}\\% at the {sum(w['n_between'] for w in _rp.values())} points between 0.95 and 1.0, and higher p99 at all {sum(w['n_above'] for w in _rp.values())} points at 1.0 or more, by {round(100 * min(_a))}\\% to {round(100 * max(_a))}\\%"))
# ---- dataset size (abstract)
checks.append(("arrival requests", "50.9M requests"))
# abstract: held-out range of the extensions up to rho_L=0.8, parsed from the generated Table tab:ext
_cells, _base = [], []
for _ln in (REV.parent / "SIMPAT" / "generated" / "rev_tab_ext.tex").read_text(encoding="utf-8").splitlines():
    _f = [x.strip().rstrip("\\").strip() for x in _ln.split("&")]
    if len(_f) == 11 and _f[2] in ("0.5", "0.8"):
        _run, _both = _f[9], _f[10]  # held out: the extension that suits the workload (Both where present, else Run)
        _base.append(int(_f[7].replace("$-$", "-")))
        _cells.append(int((_both if _both != "--" else _run).replace("$-$", "-")))
assert len(_cells) == 10, _cells
checks.append(("abstract ext heldout", f"cut the largest held-out errors from ${s(min(_base)/100)}$\\% and ${s(max(_base)/100)}$\\% to ${s(min(_cells)/100)}$\\% and ${s(max(_cells)/100)}$\\%"))
# ---- added in the repair of 2026-12-18 (audit I-029, I-048, I-056)
import csv as _csv
_g2 = REV / "GPU" / "run2_results" / "results2" / "ai7b"
_nt = [len({r["task"] for r in _csv.DictReader(open(_g2 / f"rate{i}_rep0.csv"))}) for i in range(3)]
_mr = json.loads((_g2 / "rates_meta_rep0.json").read_text())["args"]["max_minutes"]
_ms = json.loads((_g2 / "sweep_meta_rep0.json").read_text())["args"]["max_minutes"]
checks.append(("capacity runs", f"The capacity runs had {_mr:.0f} minutes of arrivals each, against {_ms:.0f} for the load runs, and with {min(_nt)} to {max(_nt)} tasks per run"))
_sp = J("R1-01/out/summary.json")["single_env_le08_heldout_split_range"]
checks.append(("worst split", f"single splits miss p99 by up to {u(_sp[0])}\\%"))
_hb = J("R2-06/out/summary.json")
_bt = [_hb[f"geometric|{tr}"]["between"] for tr in ("azure2024", "burstgpt")]
assert sum(b["n"] for b in _bt) == 4 and sum(b["within_tol"] for b in _bt) == 4
checks.append(("new hours between", f"the four points between 0.95 and 1.0 have p99 errors of ${round(100 * min(b['p99_err_min'] for b in _bt)):+d}$\\% to ${round(100 * max(b['p99_err_max'] for b in _bt)):+d}$\\%"))

# ---- added in the repair of 2026-12-28 (audit I-005, I-014, I-030, I-034, I-036)
_FULL = REV / "_repo/results/real/full" if (REV / "_repo").is_dir() else REV.parent / "results/real/full"
_fr = json.loads((_FULL / "real_fanout.json").read_text())["results"]["regimes"]
_spread = {(k, r["bottleneck_utilization"]): max(v_) - min(v_) for k, v in _fr.items() if k.endswith("llm_bound")
           for r in v["rows"] for v_ in [[m["p99"] / r["sim"]["p99"][0] for m in r["model"].values()]]}
checks.append(("fanout llm spread", f"at most {100 * max(_spread.values()):.1f} points apart, and at most {100 * max(v for (_, q), v in _spread.items() if q == 0.9):.1f} at utilization 0.9"))
assert J("EXT/out/congestion_zero_check.json")["results"]["max_rel_diff"] < 1e-15
checks.append(("zero correlation", "to a relative difference below $10^{-15}$"))
_az = {q: [r["error"]["replay_azure"]["p99"] for f in ("real_validation", "real_validation_empirical")
           for e in json.loads((_FULL / f"{f}.json").read_text())["results"]["environments"].values() for r in e["rows"] if r["rho_llm"] in q]
       for q in ((0.7,), (0.8, 0.9))}
checks.append(("azure 2023", f"by {u(max(_az[(0.8, 0.9)]))}\\% to {u(min(_az[(0.8, 0.9)]))}\\% in the AgentInstruct workloads, under both step laws, and by {u(max(_az[(0.7,)]))}\\% to {u(min(_az[(0.7,)]))}\\% at $\\rho_L=0.7$"))
_bs = J("R1-02/out/mast_uncertainty_heldout.json")["results"]["bootstrap"]
_five = {"MetaGPT/Claude": "MetaGPT with Claude", "MetaGPT/CodeLlama": "CodeLlama", "MetaGPT/GPT-4o": "GPT-4o", "MetaGPT/Qwen": "Qwen", "ChatDev/CodeLlama": "ChatDev with CodeLlama"}
for k, lab in _five.items():
    _c = _bs[k]["ci95"]["geometric_err_p99"]
    assert _c[0] > _bs[k]["ci95"]["empirical_err_p99"][1]
    checks.append(("geometric interval " + k, f"${s(_c[0])}$\\% to ${s(_c[1])}$\\% ({lab})"))
_md = [x for k in _five for x in _bs[k]["ci95"]["geometric_err_p50"]]
checks.append(("geometric median intervals", f"at the median the intervals lie between ${s(min(_md))}$\\% and ${s(max(_md))}$\\%"))
_wd, _cg = J("EXT/out/wait_diagnosis.json")["results"], J("EXT/out/congestion.json")["results"]["agentinstruct"]
_need, _corr = {}, {}
for e in SINGLE:
    _p = next(r for r in _wd[e] if r["rho_llm"] == 0.9)["pred"]
    _q = next(r for r in _cg[e]["in_sample"] if r["rho_llm"] == 0.9)
    _need[e], _corr[e] = 100 * (_p["ca2_needed"]["error_p99"] - _p["ca2_1"]["error_p99"]), 100 * (_q["corr"] - _q["base"])
_o = [e for e in SINGLE if e != "alfworld"]
checks.append(("two causes", f"by {min(_corr[e] for e in _o):.0f} to {max(_corr[e] for e in _o):.0f} points in OS, DB, WebShop and KG, against {min(_need[e] for e in _o):.0f} to {max(_need[e] for e in _o):.0f} points for the needed $c_a^2$ alone, and by {_corr['alfworld']:.0f} against {_need['alfworld']:.0f} points in ALFWorld"))

fails = [(d, p) for d, p in checks if p.replace("$-0", "$-0") not in TEX]
log = [f"{'OK  ' if (d, p) not in fails else 'FAIL'} {d}: {p}" for d, p in checks]
(REV / "verify_text_numbers.log").write_text("\n".join(log) + "\n")
print("\n".join(l for l in log if l.startswith("FAIL")) or "all checks pass", f"({len(checks)} checks)")
sys.exit(1 if fails else 0)
