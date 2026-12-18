"""R1-02 / HR-25: uncertainty of the within-run dependence ratio Dep. of Table tab:mast.

Dep. = Var_r(mean step time of run r) / (sigma^2 * mean_r(1/n_r)), the estimator of
agentq.experiments.real_mast._within_run_dependence (population variances, as there).
Per MAST group:
  * bootstrap over runs (B=2000): 95% CI of Dep.;
  * permutation null (P=2000): step times shuffled across the runs of the group, step counts kept,
    which makes steps independent by construction; reports the null 2.5/97.5 percentiles of Dep.
    and the one-sided P-value of the observed ratio.
Also records step-count summaries (MetaGPT runs have almost fixed step counts).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R1-02/dep_bootstrap.py
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import params as get_params, save  # noqa: E402

from agentq.datasets.mast import load_mast, timed_traces  # noqa: E402

PRM = get_params("real_mast")
B = 2000
P = 2000


def dep(runs: list[np.ndarray]) -> float:
    means = np.array([r.mean() for r in runs])
    counts = np.array([len(r) for r in runs], float)
    pooled = np.concatenate(runs)
    return float(means.var() / (pooled.var() * np.mean(1.0 / counts)))


def main() -> None:
    t0 = time.time()
    groups: dict[str, list] = defaultdict(list)
    for t in timed_traces(load_mast(PRM["mast_file"])):
        if t.mas in PRM["latency_frameworks"]:
            groups[f"{t.mas}/{t.llm}"].append(np.asarray(t.step_s, float))
    groups = {k: v for k, v in sorted(groups.items()) if len(v) >= PRM.get("min_runs", 30)}
    res = {}
    for name, runs in groups.items():
        rng = np.random.default_rng(11)
        obs = dep(runs)
        boot = [dep([runs[i] for i in rng.integers(0, len(runs), len(runs))]) for _ in range(B)]
        counts = np.array([len(r) for r in runs])
        pooled = np.concatenate(runs)
        cuts = np.cumsum(counts)[:-1]
        null = []
        for _ in range(P):
            null.append(dep(np.split(rng.permutation(pooled), cuts)))
        null = np.array(null)
        res[name] = {
            "dep": obs,
            "boot_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "null_ci95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
            "null_mean": float(null.mean()),
            "p_one_sided": float((1 + (null >= obs).sum()) / (P + 1)),
            "steps_min": int(counts.min()), "steps_max": int(counts.max()), "steps_mean": float(counts.mean()),
        }
        r = res[name]
        print(name, f"Dep {obs:.2f} boot {r['boot_ci95'][0]:.2f}-{r['boot_ci95'][1]:.2f} "
              f"null {r['null_ci95'][0]:.2f}-{r['null_ci95'][1]:.2f} P {r['p_one_sided']:.4f} "
              f"steps {r['steps_min']}-{r['steps_max']}", flush=True)
    save(Path(__file__).parent / "out", "dep_bootstrap", res, {**PRM, "bootstrap": B, "permutations": P}, t0,
         ".venv/Scripts/python.exe ../R1-02/dep_bootstrap.py")


if __name__ == "__main__":
    main()
