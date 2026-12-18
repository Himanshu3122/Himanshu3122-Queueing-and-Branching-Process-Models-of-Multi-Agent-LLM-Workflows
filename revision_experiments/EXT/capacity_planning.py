"""Capacity-planning case study: the smallest LLM pool k_L that meets a p99 target, per predictor vs replay.

For each AgentInstruct workload the task arrival rate is fixed at the rate that gives rho_L = 0.8 with
k_L = 8 (the paper's setting); the tool pool stays at k_T = 16. The p99 target is SLO_FACTOR times the
replayed p99 with k_L = 16 (about the unloaded tail). For k_L = 7..16 we replay the real trajectories
(Poisson arrivals, 4 seeds of 19,366 tasks, as in Table 8) and evaluate each predictor:
  geometric   original model (geometric step law)
  empirical   corrected model (empirical step law)
  class       empirical + one service class per environment (pooled workload only)
  mmk         corrected model with exponential service (M/M/k)
  noqueue     corrected model without queueing
The "true" k is the smallest k whose replayed p99 meets the target. All predictors are calibrated in sample.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/capacity_planning.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402
from ext_model import ext_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _replay, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.model import predict  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

KS = list(range(7, 17))
SLO_FACTORS = (1.1, 1.25)
ENVS = ["os", "db", "alfworld", "webshop", "kg", "mixed"]


def run_env(env: str):
    prm = get_params("real_validation_empirical")
    prm["envs"] = [env]
    opts, lat = _options(prm), _latency(prm)
    trajs = _workloads(prm)[env]
    sys_e = calibrated_system(trajs, lat, {**prm, "step_law": "empirical"}, env)[0]
    sys_g = calibrated_system(trajs, lat, {**prm, "step_law": "geometric"}, env)[0]
    rate = rate_for_llm_utilization(sys_e, 0.8)
    tasks = _replay_tasks(trajs, lat)
    n = prm["n_tasks"]
    cls = classes_for(trajs, lat, prm, True, False) if env == "mixed" else None
    rows = []
    for k in KS:
        se, sg = sys_e.with_updates(**{"llm.servers": k}), sys_g.with_updates(**{"llm.servers": k})
        ref = _replay(tasks, lambda s, r: poisson_arrivals(r, rate, n), se, prm)
        pr = {
            "geometric": predict(sg, rate, opts).p99,
            "empirical": predict(se, rate, opts).p99,
            "mmk": predict(se, rate, _options(prm, service_dist="exponential")).p99,
            "noqueue": predict(se, rate, _options(prm, use_queueing=False)).p99,
        }
        if cls:
            pr["class"] = ext_predict(se, cls, rate, opts).get("p99")
        rows.append({"k": k, "rho_llm": ref["rho_llm"][0], "replay_p99": ref["p99"][0],
                     "replay_p99_ci": ref["p99"][1], "pred_p99": pr})
    base = rows[-1]["replay_p99"]
    plans = {}
    for f in SLO_FACTORS:
        target = f * base
        def need(vals):
            # smallest k from which every larger k also meets the target (robust to replay noise)
            best = None
            for r, v in reversed(list(zip(rows, vals))):
                if v is None or v > target:
                    break
                best = r["k"]
            return best
        plans[str(f)] = {"target_s": target, "replay_k": need([r["replay_p99"] for r in rows]),
                         **{p: need([r["pred_p99"].get(p) for r in rows]) for p in rows[0]["pred_p99"]}}
    return env, {"rate": rate, "rows": rows, "plans": plans}


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(ex.map(run_env, ENVS))
    save(HERE / "out", "capacity_planning", res, {"k_llm": KS, "slo_factors": SLO_FACTORS, "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/capacity_planning.py")
    for env, r in res.items():
        for f, p in r["plans"].items():
            print(env, f, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in p.items()})


if __name__ == "__main__":
    main()
