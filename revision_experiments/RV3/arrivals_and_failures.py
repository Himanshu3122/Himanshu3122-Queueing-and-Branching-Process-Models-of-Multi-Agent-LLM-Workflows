"""Two checks behind statements of the text that no other script produces. No queue is simulated here.

1. Screening rule on the arrival hours of the first replays (Azure 2023, Mooncake), which the rule study does not
   use: busiest-minute ratio of each hour, rule value rho_L x ratio, and the arrival error (replayed p99 with the
   real hour over replayed p99 with Poisson arrivals, minus 1) from the stored replays, with the 95% half-widths.
   The Mooncake tool/agent replays keep 12,031 of 23,608 arrivals per seed, about half of the hour, so the ratio is
   also computed on the four kept parts (rotation as in rescale_arrivals).
2. Failure dependence within runs: P(failure | the previous attempt of the run failed), against the same quantity
   after the order of the attempts is shuffled inside each run (200 shuffles, 60 for SWE-Gym, seed 1). The shuffle keeps the number
   of failures of every run, so what remains above it is dependence on the order and not a difference between runs.

Run (from the repository root):  python revision_experiments/RV3/arrivals_and_failures.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

REV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REV), str(REV / "EXT")]
from common_rev import REPO, params as get_params  # noqa: E402

from agentq.experiments.real import _workloads, load_arrival_trace  # noqa: E402

out: dict = {"peak_minute_ratio": {}, "arrival_error": {}}
HOURS = {"azure": ("azure", "azure/AzureLLMInferenceTrace_conv.csv"),
         "mooncake_toolagent": ("mooncake", "mooncake/toolagent_trace.jsonl"),
         "mooncake_conversation": ("mooncake", "mooncake/conversation_trace.jsonl")}
for name, (kind, path) in HOURS.items():
    t = np.sort(np.asarray(load_arrival_trace({"kind": kind, "path": str(REPO / "data/raw" / path)})[0], float))
    t = t - t[0]
    full = int(t[-1] // 60)  # full minutes only
    counts = np.bincount((t[t < 60 * full] // 60).astype(int), minlength=full)
    out["peak_minute_ratio"][name] = {"requests": int(t.size), "minutes": full,
                                      "ratio": float(counts.max() / counts.mean())}
    if kind == "mooncake" and t.size > 12_031:
        span, parts = t[-1] + np.diff(t).mean(), []
        for seed in range(4):
            u = np.sort((t - seed / 4 * span) % span)[:12_031]
            u = u - u[0]
            m = int(u[-1] // 60)
            c = np.bincount((u[u < 60 * m] // 60).astype(int), minlength=m)
            parts.append(float(c.max() / c.mean()))
        out["peak_minute_ratio"][name]["kept_parts"] = parts

for f in ("real_validation_empirical", "real_validation_mooncake", "real_validation_swegym_empirical"):
    envs = json.loads((REPO / f"results/real/full/{f}.json").read_text())["results"]["environments"]
    for env, v in envs.items():
        for r in v["rows"]:
            p, hp = r["references"]["replay_poisson"]["p99"]
            for name in HOURS:
                ref = r["references"].get(f"replay_{name}")
                if ref:
                    out["arrival_error"][f"{f}/{env}/{name}/{r['rho_llm']}"] = {
                        "rule_value": r["rho_llm"] * out["peak_minute_ratio"][name]["ratio"],
                        "arrival_error_p99": ref["p99"][0] / p - 1,
                        "halfwidth_real": ref["p99"][1] / ref["p99"][0], "halfwidth_poisson": hp / p}

rng = np.random.default_rng(1)


def after_failure(prev, nxt):
    return float(nxt[prev].mean()), float(nxt[~prev].mean())


def within_run(runs, shuffles=200):
    runs = [np.asarray(r, bool) for r in runs if len(r) > 1]
    x, run = np.concatenate(runs), np.repeat(np.arange(len(runs)), [len(r) for r in runs])
    same = run[:-1] == run[1:]  # pairs of consecutive attempts of one run
    obs = after_failure(x[:-1][same], x[1:][same])
    sh = []
    for _ in range(shuffles):
        y = x[np.lexsort((rng.random(x.size), run))]
        sh.append(after_failure(y[:-1][same], y[1:][same])[0])
    lo, hi = np.percentile(sh, [2.5, 97.5])
    return {"observed": obs[0], "after_success": obs[1], "shuffled_mean": float(np.mean(sh)),
            "shuffled_95": [float(lo), float(hi)], "after_failure_n": int(x[:-1][same].sum())}


with gzip.open(REPO / "data/processed/swegym_records.jsonl.gz", "rt", encoding="utf-8") as fh:
    recs = [r for r in map(json.loads, fh) if r["attempts"]]
wl = _workloads(get_params("real_validation_empirical"))
out["failure_after_failure"] = {
    **{e: within_run([[a.failed for a in t.attempts] for t in wl[e]]) for e in ("os", "db", "kg")},
    "swegym_tool": within_run([[a[3] for a in r["attempts"]] for r in recs], 60),
    "swegym_exit_only": within_run([[a[4] and not a[3] for a in r["attempts"]] for r in recs], 60)}

(REV / "RV3/out").mkdir(parents=True, exist_ok=True)
(REV / "RV3/out/arrivals_and_failures.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("peak_minute_ratio", "failure_after_failure")}, indent=1))
for k, v in out["arrival_error"].items():
    print(f"{k:75s}", *(f"{a}={b:.3f}" for a, b in v.items()))
