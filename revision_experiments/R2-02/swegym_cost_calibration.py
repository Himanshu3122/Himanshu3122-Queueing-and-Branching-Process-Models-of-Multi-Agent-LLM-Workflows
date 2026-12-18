"""R2-02 / R1-13 / R1-25: does the LLM-calls-per-success formula fail when calibrated on ALL SWE-Gym runs?

Uses the authors' SWE-Gym records (agentq.datasets.swegym) and Eq. (2) via agentq.structure.
Calibrations (strict, tool-usage failure definition, as in the paper):
  A. resolved runs only (the paper's Table 7; reproduces 19.25 calls per success);
  B. all runs: p from all attempts, R = longest run of failed attempts over all runs, n_bar = mean
     successful steps over all runs; geometric law and empirical step law;
  C. as B but with R chosen (0..100) so that the model's success probability matches the measured one
     (the most favorable retry cap for the formula). Under the geometric law C_s = n_bar/(1-p) does not
     depend on R. If no R reaches the measured success probability (the smallest model P_s is at R = 0),
     this is recorded, and R = 0 (the most failure-prone setting) is reported as R0.
  D. outcome-based estimate C_s = (mean LLM calls per run) / (resolved share), evaluated held-out:
     20 random 50/50 splits by instance, estimate on one half, compare with the other half's measurement.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R2-02/swegym_cost_calibration.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import params as get_params, save  # noqa: E402

from agentq.config import WorkflowConfig  # noqa: E402
from agentq.datasets.swegym import extract_swegym, load_records  # noqa: E402
from agentq.experiments.real_swegym import _steps_and_retries  # noqa: E402
from agentq.structure import structural_quantities  # noqa: E402


def calib(recs: list[dict], step_law: str = "geometric", r_override: int | None = None) -> dict:
    sr = [_steps_and_retries(r) for r in recs]
    steps = np.array([max(1, s) for s, _ in sr], float)
    att = [a for r in recs for a in r["attempts"]]
    p = float(np.mean([a[3] for a in att]))
    r_max = int(max(m for _, m in sr)) if r_override is None else r_override
    kw = dict(mean_steps=max(1.0, float(steps.mean())), fanout_kind="poisson", fanout=1.0,
              failure_prob=min(p, 0.99), max_retries=min(r_max, 100))
    if step_law == "empirical":
        counts = np.bincount(steps.astype(int))[1:]
        kw["step_pmf"] = tuple(float(c) for c in counts / counts.sum())
    sq = structural_quantities(WorkflowConfig(**kw))
    return {"p": p, "R": r_max, "n_bar": float(steps.mean()), "model_success_prob": sq.success_prob,
            "model_calls_per_success": sq.calls_per_success, "eq2_value": float(steps.mean()) / (1 - p)}


def measured(recs: list[dict]) -> dict:
    calls = np.array([len(r["attempts"]) for r in recs], float)
    res = np.array([r["resolved"] for r in recs], bool)
    return {"runs": len(recs), "resolved_share": float(res.mean()), "mean_calls_per_run": float(calls.mean()),
            "calls_per_success": float(calls.sum() / res.sum()) if res.any() else None}


def main() -> None:
    t0 = time.time()
    prm = get_params("real_swegym")
    recs = [r for r in load_records(extract_swegym(prm["swegym_dir"], prm["swegym_records"])) if r["attempts"]]
    groups = {"all": recs, "gpt-4o": [r for r in recs if r["model"].startswith("gpt-4o")],
              "claude": [r for r in recs if r["model"].startswith("claude")]}
    out: dict = {}
    for name, g in groups.items():
        meas = measured(g)
        res = [r for r in g if r["resolved"]]
        A = calib(res)
        B_geo, B_emp = calib(g), calib(g, "empirical")
        # C: smallest R whose model success probability is at or below the measured one (geometric law)
        C = None
        for R in range(0, 101):
            c = calib(g, r_override=R)
            if c["model_success_prob"] <= meas["resolved_share"] or R == 100:
                C = c
                if c["model_success_prob"] <= meas["resolved_share"]:
                    break
        C_emp = calib(g, "empirical", r_override=C["R"])
        R0_geo, R0_emp = calib(g, r_override=0), calib(g, "empirical", r_override=0)
        out[name] = {
            "measured": meas,
            "A_resolved_only": {**A, "factor": meas["calls_per_success"] / A["model_calls_per_success"]},
            "B_all_runs_geometric": {**B_geo, "factor": meas["calls_per_success"] / B_geo["model_calls_per_success"]},
            "B_all_runs_empirical": {**B_emp, "factor": meas["calls_per_success"] / B_emp["model_calls_per_success"]},
            "C_R_matched_geometric": {**C, "factor": meas["calls_per_success"] / C["model_calls_per_success"]},
            "C_R_matched_empirical": {**C_emp, "factor": meas["calls_per_success"] / C_emp["model_calls_per_success"]},
            "R0_geometric": {**R0_geo, "factor": meas["calls_per_success"] / R0_geo["model_calls_per_success"]},
            "R0_empirical": {**R0_emp, "factor": meas["calls_per_success"] / R0_emp["model_calls_per_success"]},
            "C_matched_success_reachable": C["model_success_prob"] <= meas["resolved_share"],
            "one_over_measured_success": 1.0 / meas["resolved_share"],
        }
        print(name, {k: (round(v["model_calls_per_success"], 2), round(v["factor"], 2), round(v["model_success_prob"], 4), v["R"])
                     for k, v in out[name].items() if isinstance(v, dict) and "factor" in v}, "meas", round(meas["calls_per_success"], 1))
    # D: held-out outcome-based estimate, split by instance id
    inst = sorted({r["instance_id"] for r in recs})
    rows = []
    for s in range(20):
        rng = np.random.default_rng(500 + s)
        pick = set(rng.permutation(inst)[: len(inst) // 2])
        tr = [r for r in recs if r["instance_id"] in pick]
        te = [r for r in recs if r["instance_id"] not in pick]
        mtr, mte = measured(tr), measured(te)
        est = mtr["mean_calls_per_run"] / mtr["resolved_share"]
        rows.append({"split": s, "estimate": est, "test_measured": mte["calls_per_success"],
                     "rel_error": est / mte["calls_per_success"] - 1,
                     "formula_A_on_train": calib([r for r in tr if r["resolved"]])["model_calls_per_success"]})
    errs = np.array([r["rel_error"] for r in rows])
    out["D_outcome_based_heldout"] = {"rows": rows, "mean_rel_error": float(errs.mean()),
                                      "min_rel_error": float(errs.min()), "max_rel_error": float(errs.max())}
    # cross-model transfer of the outcome-based estimate
    for a, b in (("gpt-4o", "claude"), ("claude", "gpt-4o")):
        ma, mb = measured(groups[a]), measured(groups[b])
        out[f"D_transfer_{a}_to_{b}"] = {"estimate": ma["mean_calls_per_run"] / ma["resolved_share"],
                                         "measured": mb["calls_per_success"],
                                         "rel_error": ma["mean_calls_per_run"] / ma["resolved_share"] / mb["calls_per_success"] - 1}
    print("D held-out:", out["D_outcome_based_heldout"]["mean_rel_error"], out["D_outcome_based_heldout"]["min_rel_error"],
          out["D_outcome_based_heldout"]["max_rel_error"])
    save(Path(__file__).parent / "out", "swegym_cost_calibration", out, prm, t0,
         ".venv/Scripts/python.exe ../R2-02/swegym_cost_calibration.py")


if __name__ == "__main__":
    main()
