"""Numbers behind five statements of the text that no other script produces. Nothing is simulated here.

1. Congestion correction: variance of a task's total LLM wait implied by the shared factor V, over the target
   variance D_n * n * sigma_W^2 that the factor is built from, and the CV that V gives to a positive wait. V is
   chosen to match the covariance of two waits. It also multiplies every single wait, which adds variance.
   Per step count, before the grouping into bins and the quadrature.
2. SWE-Gym: dependence of failures that are only a non-zero exit (no tool-usage error).
3. SWE-Gym: step-count variance and token-derived LLM time per run, all runs against resolved runs.
4. Confidence half-widths of the replayed p99 (stored seeds) for SWE-Gym and for the screening-rule references.
5. Screening rule: number of distinct arrival hours behind the points of each band.

Run (from the repository root):  python revision_experiments/RV3/wording_checks.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REV), str(REV / "EXT")]
import congestion as cong  # noqa: E402
from common_rev import REPO, params as get_params  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _workloads, calibrated_system  # noqa: E402
from agentq.grid import mean as pmf_mean  # noqa: E402
from agentq.model import _join_pmf  # noqa: E402
from agentq.queueing import response_pmf, wait_parameters  # noqa: E402
from agentq.structure import pool_loads, rate_for_llm_utilization  # noqa: E402

out: dict = {}


def variance_of_total_wait(trajs, lat, prm, env, rho):
    opts = _options({**prm, "envs": [env]})
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    c = classes_for(trajs, lat, prm, False, False)[0]
    loads = pool_loads(system, rate_for_llm_utilization(system, rho))
    lam, es, k = loads.llm_arrival_rate, system.llm.mean_service, system.llm.servers
    wp = wait_parameters(lam, es, system.llm.cv, k, opts.ca2)
    m, ew2 = wp.mean_wait, 2 * wp.prob_wait * wp.conditional_mean ** 2
    vw = ew2 - m * m
    ca = float(opts.tool_ca2) if isinstance(opts.tool_ca2, (int, float)) else opts.ca2
    r_t = response_pmf(loads.tool_arrival_rate, system.tool.mean_service, system.tool.cv, system.tool.servers,
                       opts.grid, float(ca))
    wf = system.workflow
    join = pmf_mean(_join_pmf(r_t, wf.fanout, wf.fanout_kind), opts.grid) if wf.fanout else 0.0
    a, pi = 1 / (1 - c.failure_prob), np.asarray(c.step_pmf, float)
    pi = pi / pi.sum()
    acf = cong.mmk_excess_acf(lam, 1 / es, k, (es + m + join) * np.arange(1, int(len(pi) * a) + 4))
    target = implied = req = pos2 = 0.0
    for i, p in enumerate(pi):
        n = (i + 1) * a
        if p == 0:
            continue
        d, v = 1.0, 0.0
        if n > 1:
            lag = np.arange(1, int(np.floor(n - 1e-9)) + 1)
            d = 1 + 2 * np.sum((1 - lag / n) * acf[: lag.size])
            v = max(vw * (d - 1) / ((n - 1) * m * m), 0.0)
        target += p * n * vw * d
        implied += p * (n * ((1 + v) * ew2 - m * m) + n * (n - 1) * m * m * v)
        req += p * n
        pos2 += p * n * 2 * (1 + v)  # E[(positive wait / its mean)^2 | V variance v]
    return {"implied_over_target": implied / target, "cv_positive_wait": float(np.sqrt(pos2 / req - 1))}


prm = get_params("real_validation_empirical")
lat, wl = _latency(prm), _workloads(prm)
out["total_wait_variance"] = {e: {str(r): variance_of_total_wait(t, lat, prm, e, r) for r in (0.8, 0.9)}
                              for e, t in wl.items()}
out["failed_attempts"] = {e: [int(sum(a.failed for t in tr for a in t.attempts)),
                              int(sum(len(t.attempts) for t in tr))] for e, tr in wl.items()}

with gzip.open(REPO / "data/processed/swegym_records.jsonl.gz", "rt", encoding="utf-8") as fh:
    recs = [r for r in map(json.loads, fh) if r["attempts"]]


def dependence(rows, event):
    t = np.zeros((2, 2), int)
    for r in rows:
        s = [event(bool(a[3]), bool(a[4])) for a in r["attempts"]]
        for x, y in zip(s[:-1], s[1:]):
            t[int(x), int(y)] += 1
    odds, p = stats.fisher_exact(t)
    return {"p_fail_after_fail": t[1, 1] / t[1].sum(), "n_after_fail": int(t[1].sum()),
            "p_fail_after_other": t[0, 1] / t[0].sum(), "n_after_other": int(t[0].sum()),
            "odds_ratio": float(odds), "fisher_p": float(p)}


exit_only = lambda tool, fail: fail and not tool  # noqa: E731
out["swegym_failures"] = {
    "tool": dependence(recs, lambda tool, fail: tool), "any": dependence(recs, lambda tool, fail: fail),
    "exit_only": dependence(recs, exit_only),
    **{f"exit_only_{m}": dependence([r for r in recs if r["model"].startswith(m)], exit_only)
       for m in ("gpt-4o", "claude")}}
out["swegym_runs"] = {}
for m in ("gpt-4o", "claude"):
    rows = [r for r in recs if r["model"].startswith(m)]
    for name, sel in (("all", rows), ("resolved", [r for r in rows if r["resolved"]])):
        steps = np.array([sum(1 for a in r["attempts"] if not a[3]) for r in sel])
        t = np.array([sum(0.25 + 0.0002 * a[0] + 0.025 * a[1] for a in r["attempts"]) for r in sel])
        out["swegym_runs"][f"{m}/{name}"] = {"runs": len(sel), "step_var": float(steps.var()),
                                             "llm_time_mean": float(t.mean()), "llm_time_p99": float(np.percentile(t, 99))}

env = json.loads((REPO / "results/real/full/real_validation_swegym_empirical.json").read_text())["results"]["environments"]
out["halfwidth_swegym"] = {k: {str(r["rho_llm"]): r["references"]["replay_poisson"]["p99"][1] / r["references"]["replay_poisson"]["p99"][0]
                               for r in v["rows"]} for k, v in env.items()}
ra = json.loads((REV / "EXT/out/rule_arrival_error.json").read_text())["results"]
out["halfwidth_rule"] = {f"{p['workload']}/{p['rho_llm']}": p["poisson_p99"][1] / p["poisson_p99"][0] for p in ra["poisson"]}
key = lambda r: (r["trace"], r["hour"])  # noqa: E731
low, mid, high = ([r for r in ra["rows"] if a <= r["x"] < b] for a, b in ((0, 0.95), (0.95, 1), (1, 99)))
big = [r for r in low if abs(r["arrival_error_p99"]) > 0.2]
out["rule_hours"] = {n: [len(x), len({key(r) for r in x})] for n, x in
                     (("all", ra["rows"]), ("below", low), ("between", mid), ("above", high), ("below_exceptions", big))}
out["rule_between_over_20pct"] = sum(abs(r["arrival_error_p99"]) > 0.2 for r in mid)

(REV / "RV3/out").mkdir(parents=True, exist_ok=True)
(REV / "RV3/out/wording_checks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
