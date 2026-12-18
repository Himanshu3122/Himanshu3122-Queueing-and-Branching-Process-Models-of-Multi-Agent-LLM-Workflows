"""Extended model on MAST at zero load: empirical step law with and without the run-level factor.

Same groups, model call and step-time moments as variant (b) of the paper (R1-02/mast_uncertainty_heldout.py),
with tau2 = log(1 + c_U^2) from the moment estimator of ext_model.run_factor_tau2 on the calibration runs.
In sample: all runs. Held out: the same 20 random half splits as R1-02 (seed 100+split).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/run_mast.py
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402
from ext_model import ServiceClass, ext_predict, run_factor_tau2  # noqa: E402

from agentq.config import PoolConfig, SystemConfig, WorkflowConfig  # noqa: E402
from agentq.datasets.mast import load_mast, timed_traces  # noqa: E402
from agentq.experiments.paper import _options  # noqa: E402

PRM = get_params("real_mast")
SPLITS = 20


def predict_group(runs: list[np.ndarray], run_level: bool) -> tuple[float, float, float]:
    steps = np.array([len(r) for r in runs])
    pooled = np.concatenate(runs)
    m = float(pooled.mean())
    cv = float(max(pooled.std() / m, 0.05))
    counts = np.bincount(steps)[1:]
    pmf = tuple(float(c) for c in counts / counts.sum())
    tau2 = run_factor_tau2(runs) if run_level else 0.0
    system = SystemConfig(name="mast", workflow=WorkflowConfig(mean_steps=float(steps.mean()), fanout_kind="fixed", fanout=0,
                                                               failure_prob=0.0, max_retries=0),
                          llm=PoolConfig(servers=1, mean_service=max(m, 1e-3), cv=cv), tool=PoolConfig(servers=1, mean_service=1.0, cv=1.0))
    c = ServiceClass(1.0, pmf, 0.0, 0, max(m, 1e-3), cv, tau2, 0, "fixed")
    out = ext_predict(system, [c], 1e-9, _options(PRM), use_queueing=False)
    return out["p50"], out["p99"], tau2


def one_group(item):
    name, runs = item
    meas = np.array([r.sum() for r in runs])
    res = {"runs": len(runs), "in_sample": {}, "heldout": []}
    for law, rl in (("emp", False), ("emp+run", True)):
        p50, p99, tau2 = predict_group(runs, rl)
        res["in_sample"][law] = {"p50": p50 / np.percentile(meas, 50) - 1, "p99": p99 / np.percentile(meas, 99) - 1, "tau2": tau2}
    for s in range(SPLITS):
        ix = np.random.default_rng(100 + s).permutation(len(runs))
        tr, te = ix[: len(runs) // 2], ix[len(runs) // 2:]
        te50, te99 = np.percentile(meas[te], 50), np.percentile(meas[te], 99)
        row = {"split": s}
        for law, rl in (("emp", False), ("emp+run", True)):
            p50, p99, _ = predict_group([runs[i] for i in tr], rl)
            row[law] = {"p50": p50 / te50 - 1, "p99": p99 / te99 - 1}
        res["heldout"].append(row)
    return name, res


def main() -> None:
    t0 = time.time()
    groups: dict[str, list] = defaultdict(list)
    for t in timed_traces(load_mast(PRM["mast_file"])):
        if t.mas in PRM["latency_frameworks"]:
            groups[f"{t.mas}/{t.llm}"].append(np.asarray(t.step_s, float))
    groups = {k: v for k, v in sorted(groups.items()) if len(v) >= PRM.get("min_runs", 30)}
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = dict(ex.map(one_group, groups.items()))
    save(HERE / "out", "ext_mast", res, {**PRM, "splits": SPLITS, "split_seed": "100+split", "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/run_mast.py")
    for g, r in res.items():
        a, b = r["in_sample"]["emp"], r["in_sample"]["emp+run"]
        h = {k: (np.mean([x[k]["p50"] for x in r["heldout"]]), np.mean([x[k]["p99"] for x in r["heldout"]])) for k in ("emp", "emp+run")}
        print(f"{g:20s} tau2 {b['tau2']:.3f} | in emp {100*a['p50']:+.0f}/{100*a['p99']:+.0f} run {100*b['p50']:+.0f}/{100*b['p99']:+.0f}"
              f" | out emp {100*h['emp'][0]:+.0f}/{100*h['emp'][1]:+.0f} run {100*h['emp+run'][0]:+.0f}/{100*h['emp+run'][1]:+.0f}")


if __name__ == "__main__":
    main()
