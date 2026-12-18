"""R1-02, R1-24, R2-07, R1-01 (MAST part): uncertainty and held-out tests of the zero-load latency test.

Uses the authors' MAST loader and the same model call as agentq.experiments.real_mast._latency_test.
Per framework/LLM group:
  1. bootstrap (B=1000 resamples of runs): 95% CI of the measured p50/p99, and of the model errors when the
     model is re-calibrated on every bootstrap sample (the whole calibrate-then-compare pipeline);
  2. held-out: 20 random 50/50 splits of runs; calibrate step law + step-time mean/CV on one half, compare
     with the measured p50/p99 of the other half;
  3. cross-LLM step-law transfer within a framework: the step law of LLM A with the step-time moments of
     LLM B, compared with B's measured latency (does the step law transfer across LLMs?).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R1-02/mast_uncertainty_heldout.py
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import params as get_params, save  # noqa: E402

from agentq.config import PoolConfig, SystemConfig, WorkflowConfig  # noqa: E402
from agentq.datasets.mast import load_mast, timed_traces  # noqa: E402
from agentq.experiments.paper import _options  # noqa: E402
from agentq.model import predict  # noqa: E402

B = 1000          # bootstrap resamples (measured percentiles, empirical-law errors)
B_GEO = 200       # geometric-law errors: each prediction takes up to ~10 s on the 40,000-point grid
SPLITS = 20


def fit(groups_steps: np.ndarray, pooled: np.ndarray, law: str, step_counts_for_law: np.ndarray | None = None):
    """Model prediction (p50, p99) from step counts and pooled step times, as in real_mast._latency_test."""
    sc = step_counts_for_law if step_counts_for_law is not None else groups_steps
    mean_s = float(pooled.mean())
    cv = float(max(pooled.std() / mean_s, 0.05))
    system = SystemConfig(
        name="mast",
        workflow=WorkflowConfig(mean_steps=float(sc.mean()), fanout_kind="fixed", fanout=0, failure_prob=0.0,
                                max_retries=0),
        llm=PoolConfig(servers=1, mean_service=max(mean_s, 1e-3), cv=cv),
        tool=PoolConfig(servers=1, mean_service=1.0, cv=1.0),
    )
    if law == "empirical":
        counts = np.bincount(sc.astype(int))[1:]
        system = system.with_updates(**{"workflow.step_pmf": tuple(float(c) for c in counts / counts.sum())})
    pred = predict(system, 1e-9, _options(PRM, use_queueing=False)).to_dict()
    return pred["p50"], pred["p99"]


PRM = get_params("real_mast")


def one_group(item):
    name, g = item
    rng = np.random.default_rng(7)
    steps = np.array([len(t.step_s) for t in g], float)
    meas = np.array([sum(t.step_s) for t in g])
    full = {law: fit(steps, np.concatenate([t.step_s for t in g]), law) for law in ("geometric", "empirical")}
    m50, m99 = np.percentile(meas, 50), np.percentile(meas, 99)
    boot = defaultdict(list)
    for _ in range(B):
        ix = rng.integers(0, len(g), len(g))
        gb = [g[i] for i in ix]
        sb = steps[ix]
        mb = meas[ix]
        b50, b99 = np.percentile(mb, 50), np.percentile(mb, 99)
        boot["meas_p50"].append(b50)
        boot["meas_p99"].append(b99)
        pooled = np.concatenate([t.step_s for t in gb])
        for law in (("geometric", "empirical") if len(boot["meas_p50"]) <= B_GEO else ("empirical",)):
            p50, p99 = fit(sb, pooled, law)
            boot[f"{law}_err_p50"].append(p50 / b50 - 1)
            boot[f"{law}_err_p99"].append(p99 / b99 - 1)
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
    boot_out = {
        "runs": len(g), "measured_p50": float(m50), "measured_p99": float(m99),
        "point_error": {law: {"p50": full[law][0] / m50 - 1, "p99": full[law][1] / m99 - 1} for law in full},
        "ci95": ci,
        # how many runs lie above the empirical p99 (order-statistic support of the p99 estimate)
        "runs_above_p99": int((meas > m99).sum()),
    }
    # held-out splits
    rows = []
    for s in range(SPLITS):
        r2 = np.random.default_rng(100 + s)
        ix = r2.permutation(len(g))
        tr, te = ix[: len(g) // 2], ix[len(g) // 2:]
        pooled_tr = np.concatenate([g[i].step_s for i in tr])
        te50, te99 = np.percentile(meas[te], 50), np.percentile(meas[te], 99)
        row = {"split": s}
        for law in ("geometric", "empirical"):
            p50, p99 = fit(steps[tr], pooled_tr, law)
            row[law] = {"p50": p50 / te50 - 1, "p99": p99 / te99 - 1}
        pooled_te = np.concatenate([g[i].step_s for i in te])
        p50, p99 = fit(steps[te], pooled_te, "empirical")
        row["empirical_insample_test"] = {"p50": p50 / te50 - 1, "p99": p99 / te99 - 1}
        rows.append(row)
    held_out = {
        "rows": rows,
        "mean_abs": {k: {q: float(np.mean([abs(r[k][q]) for r in rows])) for q in ("p50", "p99")}
                     for k in ("geometric", "empirical", "empirical_insample_test")},
        "mean": {k: {q: float(np.mean([r[k][q] for r in rows])) for q in ("p50", "p99")}
                 for k in ("geometric", "empirical", "empirical_insample_test")},
    }
    return name, boot_out, held_out




def main() -> None:
    t0 = time.time()
    records = load_mast(PRM["mast_file"])
    groups: dict[str, list] = defaultdict(list)
    for t in timed_traces(records):
        if t.mas in PRM["latency_frameworks"]:
            groups[f"{t.mas}/{t.llm}"].append(t)
    groups = {k: v for k, v in sorted(groups.items()) if len(v) >= PRM.get("min_runs", 30)}
    res: dict = {"bootstrap": {}, "heldout": {}, "transfer": {}}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=7) as ex:
        for name, b, h in ex.map(one_group, groups.items()):
            res["bootstrap"][name], res["heldout"][name] = b, h
            print(name, "boot meas p99 CI", [round(x) for x in b["ci95"]["meas_p99"]], "emp p99 err CI",
                  [round(100 * x) for x in b["ci95"]["empirical_err_p99"]], "geo p99 err CI",
                  [round(100 * x) for x in b["ci95"]["geometric_err_p99"]],
                  "| heldout mean emp p99", round(100 * h["mean"]["empirical"]["p99"]), flush=True)
    # cross-LLM step-law transfer within each framework
    for fw in ("MetaGPT", "ChatDev"):
        names = [n for n in groups if n.startswith(fw + "/")]
        for a in names:
            for b in names:
                if a == b:
                    continue
                ga, gb = groups[a], groups[b]
                sa = np.array([len(t.step_s) for t in ga], float)
                sb = np.array([len(t.step_s) for t in gb], float)
                pooled_b = np.concatenate([t.step_s for t in gb])
                mb = np.array([sum(t.step_s) for t in gb])
                p50, p99 = fit(sb, pooled_b, "empirical", step_counts_for_law=sa)
                res["transfer"][f"{a} -> {b}"] = {"p50": p50 / np.percentile(mb, 50) - 1, "p99": p99 / np.percentile(mb, 99) - 1,
                                                  "mean_steps_source": float(sa.mean()), "mean_steps_target": float(sb.mean())}
    save(Path(__file__).parent / "out", "mast_uncertainty_heldout", res, {**PRM, "bootstrap": B, "splits": SPLITS}, t0,
         ".venv/Scripts/python.exe ../R1-02/mast_uncertainty_heldout.py")
    for k, v in res["transfer"].items():
        print(k, f"p50 {100*v['p50']:+.0f} p99 {100*v['p99']:+.0f}")


if __name__ == "__main__":
    main()
