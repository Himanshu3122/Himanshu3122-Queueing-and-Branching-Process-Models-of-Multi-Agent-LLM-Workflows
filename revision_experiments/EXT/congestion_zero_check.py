"""Check that the congestion correction reproduces the uncorrected prediction when every r_l is 0.

mmk_excess_acf is replaced by zeros, so congestion_predict runs its full path (six step-count bins, V, its
quadratures) with no correlation. It is compared with ext_predict (the model without the correction) for the
corrected model in the six AgentInstruct workloads, for the class model in the pooled workload, and for the run
factor in DB. The run factor is integrated with the same number of nodes in both (RUN_NODES). Time grid, folding
and loads are those of the paper's predictions. Writes out/congestion_zero_check.json.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/congestion_zero_check.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import REPO, params as get_params, save  # noqa: E402
import congestion as C  # noqa: E402
from ext_model import ext_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _workloads, calibrated_system  # noqa: E402

ENVS = ("os", "db", "alfworld", "webshop", "kg", "mixed")


def main():
    t0 = time.time()
    C.mmk_excess_acf = lambda lam, mu, k, lags: np.zeros(len(lags))
    prm = get_params("real_validation_empirical")
    opts, lat = _options(prm), _latency(prm)
    stored = json.loads((REPO / "results/real/full/real_validation_empirical.json").read_text())["results"]["environments"]
    rows = []
    for env in ENVS:
        p = {**prm, "envs": [env]}
        trajs = _workloads(p)[env]
        system = calibrated_system(trajs, lat, {**p, "step_law": "empirical"}, env)[0]
        variants = {"corrected": classes_for(trajs, lat, p, False, False)}
        if env == "mixed":
            variants["class"] = classes_for(trajs, lat, p, True, False)
        if env == "db":
            variants["run"] = classes_for(trajs, lat, p, False, True)
        for r in stored[env]["rows"]:
            if r["rho_llm"] not in (0.5, 0.8, 0.9):
                continue
            for name, cl in variants.items():
                a = C.congestion_predict(system, cl, r["rate"], opts)
                b = ext_predict(system, cl, r["rate"], opts, nodes=C.RUN_NODES)
                d = {q: abs(a[q] / b[q] - 1) for q in ("mean", "p50", "p99")}
                rows.append({"env": env, "variant": name, "rho_llm": r["rho_llm"], "rel_diff": d})
                print(env, name, r["rho_llm"], d, flush=True)
    worst = max(max(x["rel_diff"].values()) for x in rows)
    print("largest relative difference", worst)
    save(HERE / "out", "congestion_zero_check", {"rows": rows, "max_rel_diff": worst}, {"design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/congestion_zero_check.py")


if __name__ == "__main__":
    main()
