"""More replay seeds for the two-tenant pool (multitenant.py), so the SWE-Gym tenant's p99 rests on more tasks.

Same combined sample (seed 7), calibration, rates and replay mechanics as multitenant.py; seeds 3..9 are added
to the stored seeds 0..2, giving 10 seeds per point (seeds 0..2 are replayed again and checked against the stored
per-seed p99). Besides the mean of per-seed p99, the p99 of all successful tasks of a tenant pooled over the 10
seeds is reported, because one seed has only about 20 or 70 successful SWE-Gym tasks. Predictions are not recomputed (they do not depend on the
replay seed). Writes out/multitenant_seeds.json with per-tenant p99 per seed, the number of successful tasks per
tenant, and the errors of the stored predictions against the 10-seed mean.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/multitenant_seeds.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import save  # noqa: E402
import multitenant as MT  # noqa: E402

from agentq.experiments.real import _latency, _replay_tasks, calibrated_system  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

NEW_SEEDS = range(0, 10)


def job(args):
    stored = args
    f, rho = stored["work_share_swegym"], stored["rho_llm"]
    t0 = time.time()
    prm, ai, sw = MT.load_tenants()
    lat = _latency(prm)
    s = stored["task_share_swegym"]
    rng = np.random.default_rng(7)
    n_s = int(round(s * MT.M))
    pick_s = rng.integers(0, len(sw), n_s)
    pick_a = rng.integers(0, len(ai), MT.M - n_s)
    trajs = [sw[i] for i in pick_s] + [ai[i] for i in pick_a]
    tenant = np.array([1] * n_s + [0] * (MT.M - n_s))
    system = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, f"mt{f}")[0]
    assert abs(system.llm.mean_service - stored["llm_mean_service"]) < 1e-9
    rate = rate_for_llm_utilization(system, rho)
    assert abs(rate - stored["rate"]) < 1e-12
    tasks = _replay_tasks(trajs, lat)
    n = prm["n_tasks"]
    reps = {"all": [], "swegym": [], "agentinstruct": []}
    pooled = {"all": [], "swegym": [], "agentinstruct": []}
    counts = {"swegym": [], "agentinstruct": []}
    for seed in NEW_SEEDS:
        r = np.random.default_rng(10_000 + seed)
        arr = poisson_arrivals(r, rate, n)
        idx = r.integers(0, len(tasks), arr.size)
        res = MT.replay_tagged([tasks[i] for i in idx], arr, system.llm.servers, system.tool, seed=seed)
        ok = res[res[:, 3] == 1]
        ten = tenant[idx[ok[:, 0].astype(int)]]
        reps["all"].append(float(np.percentile(ok[:, 2], 99)))
        reps["swegym"].append(float(np.percentile(ok[ten == 1, 2], 99)))
        reps["agentinstruct"].append(float(np.percentile(ok[ten == 0, 2], 99)))
        pooled["all"].append(ok[:, 2])
        pooled["swegym"].append(ok[ten == 1, 2])
        pooled["agentinstruct"].append(ok[ten == 0, 2])
        if seed < 3:
            for k_ in reps:
                assert abs(reps[k_][-1] - stored["replay_p99_seeds"][k_][seed]) < 1e-9
        counts["swegym"].append(int((ten == 1).sum()))
        counts["agentinstruct"].append(int((ten == 0).sum()))
    mean = {k: float(np.mean(v)) for k, v in reps.items()}
    pool = {k: float(np.percentile(np.concatenate(v), 99)) for k, v in pooled.items()}
    half = {k: float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in reps.items()}
    pred = stored["pred_p99"]
    err = {m: {p: pred[m][p] / mean[p] - 1.0 for p in mean} for m in pred}
    err_pool = {m: {p: pred[m][p] / pool[p] - 1.0 for p in pool} for m in pred}
    return {"work_share_swegym": f, "rho_llm": rho, "seeds": len(reps["all"]), "replay_p99": mean,
            "replay_p99_ci_half": half, "replay_p99_seeds": reps, "successes_new_seeds": counts,
            "error_p99": err, "replay_p99_pooled": pool, "error_p99_pooled": err_pool, "seconds": time.time() - t0}


def main():
    t0 = time.time()
    rows = json.loads((HERE / "out" / "multitenant.json").read_text())["results"]["rows"]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(job, rows))
    for r in res:
        print(r["work_share_swegym"], r["rho_llm"], {k: round(v, 1) for k, v in r["replay_p99"].items()}, "pooled", {k: round(v, 1) for k, v in r["replay_p99_pooled"].items()},
              "sw succ/seed", np.mean(r["successes_new_seeds"]["swegym"]), flush=True)
    save(HERE / "out", "multitenant_seeds", {"rows": res}, {"new_seeds": list(NEW_SEEDS), "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/multitenant_seeds.py")


if __name__ == "__main__":
    main()
