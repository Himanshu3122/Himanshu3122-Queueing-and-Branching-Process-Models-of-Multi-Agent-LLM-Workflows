"""Probe: does the exact M/M/k autocorrelation of the excess queue predict the measured within-task wait
dependence (Dep_W of wait_diagnosis.json)? Predicted vs measured Dep_W per workload and rho, with the same
correlation (congestion.mmk_excess_acf) and the same time between requests (Delta) as congestion.py.
Writes out/congestion_probe.json.
Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/congestion_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402
from congestion import mmk_excess_acf  # noqa: E402
import time  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.grid import mean as pmf_mean  # noqa: E402
from agentq.model import _join_pmf  # noqa: E402
from agentq.queueing import response_pmf  # noqa: E402

from agentq.experiments.real import _latency, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.queueing import wait_parameters  # noqa: E402
from agentq.structure import pool_loads, rate_for_llm_utilization  # noqa: E402


def main():
    t0 = time.time()
    out = []
    wd = json.loads((HERE / "out" / "wait_diagnosis.json").read_text())["results"]
    prm = get_params("real_validation_empirical")
    for env in ("os", "db", "alfworld", "webshop", "kg", "mixed"):
        p = {**prm, "envs": [env]}
        lat = _latency(p)
        trajs = _workloads(p)[env]
        system, _ = calibrated_system(trajs, lat, p, env)
        tasks = _replay_tasks(trajs, lat)
        calls = np.array([len(t[0]) for t in tasks])
        for r in wd[env]:
            rho = r["rho_llm"]
            rate = rate_for_llm_utilization(system, rho)
            lam = pool_loads(system, rate).llm_arrival_rate
            es = system.llm.mean_service
            wp = wait_parameters(lam, es, system.llm.cv, system.llm.servers)
            opts = _options(p)
            r_t = response_pmf(pool_loads(system, rate).tool_arrival_rate, system.tool.mean_service, system.tool.cv,
                               system.tool.servers, opts.grid, opts.ca2)
            join = pmf_mean(_join_pmf(r_t, system.workflow.fanout, system.workflow.fanout_kind), opts.grid) \
                if system.workflow.fanout else 0.0
            delta = es + wp.mean_wait + join
            cmax = int(calls.max())
            acf = mmk_excess_acf(lam, 1 / es, system.llm.servers, delta * np.arange(1, cmax))
            # predicted Dep for task means: Var(mean)/ (sigma^2 mean(1/n)) = E[(1/n)(1 + 2 sum_m (1-m/n) r_m)] / E[1/n]
            num = np.mean([(1 + 2 * np.sum((1 - np.arange(1, n) / n) * acf[: n - 1])) / n if n > 1 else 1.0 for n in calls])
            dep_pred = num / np.mean(1.0 / calls)
            print(f"{env:9s} rho={rho} delta={delta:.2f}s acf(1)={acf[0]:.3f} acf(10)={acf[min(9, cmax-2)]:.3f} "
                  f"Dep_W pred={dep_pred:.2f} meas={r['wait_dep']:.2f}", flush=True)
            out.append({"env": env, "rho_llm": rho, "delta_s": delta, "acf_lag1": float(acf[0]),
                        "dep_w_pred": float(dep_pred), "dep_w_measured": r["wait_dep"]})
    save(HERE / "out", "congestion_probe", {"rows": out}, {"design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/congestion_probe.py")


if __name__ == "__main__":
    main()
