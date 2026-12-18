"""Multi-tenant predictions with class weights set by the observed success rate (no new replays).

multitenant.py weights the classes by share * P_s, with P_s from the retry formula. For SWE-Gym the formula
gives P_s = 1 (no failed attempts are recorded; runs fail at the end, Sec. 7), whereas 8.1% of runs succeed, so
SWE-Gym is over-weighted among successful tasks. Here each class share is multiplied by observed success rate /
model P_s, both from the calibration sample. The replays are those stored in out/multitenant.json.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/multitenant_reweight.py
"""
from __future__ import annotations
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common_rev import save  # noqa: E402
import multitenant as MT  # noqa: E402
from congestion import congestion_predict  # noqa: E402
from ext_model import ext_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402
from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, calibrated_system  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402


def model_ps(c):
    s = 1.0 - c.failure_prob ** (c.max_retries + 1)
    pi = np.asarray(c.step_pmf)
    return float((pi * s ** np.arange(1, pi.size + 1)).sum())


def job(args):
    f, rho, stored = args
    prm, ai, sw = MT.load_tenants()
    lat = _latency(prm)
    s = stored["task_share_swegym"]
    rng = np.random.default_rng(7)
    n_s = int(round(s * MT.M))
    pick_s = rng.integers(0, len(sw), n_s)
    pick_a = rng.integers(0, len(ai), MT.M - n_s)
    trajs = [sw[i] for i in pick_s] + [ai[i] for i in pick_a]
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, f"mt{f}")[0]
    assert abs(system.llm.mean_service - stored["llm_mean_service"]) < 1e-9
    opts = replace(_options(prm), grid=MT.GRID)
    rate = rate_for_llm_utilization(system, rho)
    obs = {"swegym": float(np.mean([t.success for t in trajs[:n_s]])),
           "agentinstruct": float(np.mean([t.success for t in trajs[n_s:]]))}
    pred = {}
    for name, rl in (("class", False), ("class+run", True)):
        c_sw = classes_for(trajs[:n_s], lat, prm, False, rl)
        c_ai = classes_for(trajs[n_s:], lat, prm, True, rl)
        cl = {"swegym": [replace(c, share=c.share * s * obs["swegym"] / model_ps(c)) for c in c_sw],
              "agentinstruct": [replace(c, share=c.share * (1 - s) * obs["agentinstruct"] / model_ps(c)) for c in c_ai]}
        pred[name + " (obs. success)"] = ext_predict(system, cl["swegym"] + cl["agentinstruct"], rate, opts)["p99"]
        if rl:
            pred["class+run+corr (obs. success)"] = congestion_predict(system, cl["swegym"] + cl["agentinstruct"], rate, opts)["p99"]
    ref = stored["replay_p99"]["all"]
    return {"work_share_swegym": f, "rho_llm": rho, "observed_success": obs,
            "pred_p99_all": pred, "error_p99_all": {k: v / ref - 1.0 for k, v in pred.items()}}


def main():
    t0 = time.time()
    rows = json.loads((HERE / "out" / "multitenant.json").read_text())["results"]["rows"]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(job, [(r["work_share_swegym"], r["rho_llm"], r) for r in rows]))
    for r in res:
        print(r["work_share_swegym"], r["rho_llm"], r["observed_success"], {k: round(100 * v) for k, v in r["error_p99_all"].items()})
    save(HERE / "out", "multitenant_reweight", {"rows": res}, {"design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/multitenant_reweight.py")


if __name__ == "__main__":
    main()
