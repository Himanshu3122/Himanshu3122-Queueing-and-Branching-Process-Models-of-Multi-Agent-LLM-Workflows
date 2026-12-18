"""Total error of the extended model on the rule replays (no new replays).

For the pooled AgentInstruct workload (one service class per environment) and SWE-Gym (both models; run-level
factor, and classes = models with run factor), the extended model's p99 at each (workload, rho_L) rate of
rule_arrival_error.json is compared with the stored replays driven by the 35 real arrival hours and with the
Poisson replay. KG is left out: its run factor is tau2 = 0.002 and it pools no classes, so its extended model
equals the corrected model.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/rule_ext_model.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "R2-06"))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402
from ext_model import ext_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402
import rule_heldout_hours as R  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _workloads, calibrated_system  # noqa: E402

TOL = 0.20


def setup(wl):
    if wl == "pooled":
        prm = get_params("real_azure2024_empirical")
        name = prm["workload"]
        trajs = _workloads({**prm, "envs": [name]})[name]
    else:
        prm = get_params("real_validation_swegym_empirical")
        prm["envs"] = ["all"]
        trajs, name = _workloads(prm)["all"], "swegym"
    lat = _latency(prm)
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, name)[0]
    variants = {"class": classes_for(trajs, lat, prm, True, False)} if wl == "pooled" else \
               {"run": classes_for(trajs, lat, prm, False, True), "class+run": classes_for(trajs, lat, prm, True, True)}
    return prm, system, variants


def main() -> None:
    t0 = time.time()
    d = json.loads((HERE / "out" / "rule_arrival_error.json").read_text())["results"]
    out = {}
    for wl in ("pooled", "swegym"):
        prm, system, variants = setup(wl)
        opts = _options(prm)
        pois = {p["rho_llm"]: p for p in d["poisson"] if p["workload"] == wl}
        res = {}
        for v, cl in variants.items():
            pred = {rho: ext_predict(system, cl, p["rate"], opts)["p99"] for rho, p in pois.items()}
            rows = [{"x": r["x"], "rho_llm": r["rho_llm"], "err": pred[r["rho_llm"]] / r["replay_p99"][0] - 1.0}
                    for r in d["rows"] if r["workload"] == wl]
            bands = {}
            for b, lo, hi in (("below", -1, R.THRESHOLD), ("between", R.THRESHOLD, 1.0), ("above", 1.0, 9)):
                e = [r["err"] for r in rows if lo <= r["x"] < hi]
                bands[b] = {"n": len(e), "within_tol": int(sum(abs(x) <= TOL for x in e)), "under": int(sum(x < 0 for x in e)),
                            "min": min(e), "max": max(e)}
            res[v] = {"poisson_error_p99": {str(rho): pred[rho] / p["poisson_p99"][0] - 1.0 for rho, p in pois.items()},
                      "bands": bands}
        out[wl] = res
    save(HERE / "out", "rule_ext_model", out, {"tolerance": TOL, "threshold": R.THRESHOLD, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/rule_ext_model.py")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
