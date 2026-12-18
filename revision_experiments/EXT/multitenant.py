"""Multi-tenant shared pool: SWE-Gym and AgentInstruct tasks share one LLM pool and one tool pool.

Two tenants with very different workflows share k_L = 8 LLM servers: SWE-Gym (all runs; long runs, mean LLM
service about 6.4 s) and the pooled AgentInstruct workload (six environments, mean service about 1.4 s). The
tenant mix is set by the share of LLM work f that SWE-Gym contributes (f = 0.2 and 0.5). A combined workload of
M = 20,000 recorded tasks is drawn with replacement from the two tenants at the matching task shares; the
replay (Poisson arrivals, 3 seeds, 12,031 tasks, the paper's replay mechanics) runs this workload and records
each task's tenant, so the p99 is measured per tenant as well as overall.

Predictors (all from the calibration of the same combined sample, no parameter fitted to the replays):
  pooled     the paper's model calibrated on the combined workload as if it were one (one step law, one service
             distribution); it cannot tell the tenants apart, so it gives one prediction for both
  class      service classes (Sec. 3): SWE-Gym one class, AgentInstruct one class per environment; the pools,
             load and wait are those of the combined calibration
  class+run  plus the run-level factor of each class
  +corr      class+run plus the task-level congestion correction (EXT/congestion.py)
Per-tenant predictions use the same shared wait and only that tenant's classes.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/multitenant.py
"""

from __future__ import annotations

import heapq
import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_rev import params as get_params, save  # noqa: E402
from congestion import congestion_predict  # noqa: E402
from ext_model import ext_predict  # noqa: E402
from run_agentinstruct import classes_for  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.grid import Grid  # noqa: E402
from agentq.model import predict  # noqa: E402
from agentq.queueing import lognormal_params  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.sim.replay import simulate_replay  # noqa: E402
from agentq.structure import rate_for_llm_utilization  # noqa: E402

M = 20_000
WORK_SHARES = (0.2, 0.5)
RHOS = (0.5, 0.8, 0.9)
GRID = Grid(dt=0.05, n=80_000)


def replay_tagged(tasks, arr, k_l, tool, seed=0, warmup_fraction=0.1):
    """agentq.sim.replay.simulate_replay, returning (arrival index, latency, success) per finished task."""
    rng = np.random.default_rng(seed)
    mu_t, sg_t = lognormal_params(tool.mean_service, tool.cv)
    events, seq = [], 0

    def push(t, kind, job):
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, job))

    for i, t in enumerate(arr):
        push(float(t), 0, i)
    busy, servers = {1: 0, 2: 0}, {1: k_l, 2: tool.servers}
    queues = {1: deque(), 2: deque()}
    cursor = np.zeros(arr.size, dtype=np.int64)
    pending = np.zeros(arr.size, dtype=np.int64)
    results = []

    def duration(pool, job):
        return tasks[job][0][int(cursor[job])][0] if pool == 1 else float(rng.lognormal(mu_t, sg_t))

    def submit(pool, now, job):
        if busy[pool] < servers[pool]:
            busy[pool] += 1
            push(now + duration(pool, job), pool, job)
        else:
            queues[pool].append(job)

    def release(pool, now):
        busy[pool] -= 1
        if queues[pool]:
            job = queues[pool].popleft()
            busy[pool] += 1
            push(now + duration(pool, job), pool, job)

    def next_attempt(now, job):
        if cursor[job] >= len(tasks[job][0]):
            results.append((job, float(arr[job]), now - float(arr[job]), int(tasks[job][1])))
            return
        submit(1, now, job)

    while events:
        now, _, kind, job = heapq.heappop(events)
        if kind == 0:
            next_attempt(now, job)
        elif kind == 1:
            release(1, now)
            k = tasks[job][0][int(cursor[job])][1]
            if k == 0:
                cursor[job] += 1
                next_attempt(now, job)
            else:
                pending[job] = k
                for _ in range(k):
                    submit(2, now, job)
        else:
            release(2, now)
            pending[job] -= 1
            if pending[job] == 0:
                cursor[job] += 1
                next_attempt(now, job)
    res = np.array(results)
    horizon = float(arr[-1])
    return res[res[:, 1] >= arr[0] + warmup_fraction * (horizon - arr[0])]


def load_tenants():
    pa = get_params("real_azure2024_empirical")
    ai = _workloads({**pa, "envs": [pa["workload"]]})[pa["workload"]]
    ps = get_params("real_validation_swegym_empirical")
    sw = _workloads({**ps, "envs": ["all"]})["all"]
    return pa, ai, sw


def job(args):
    f, rho = args
    t0 = time.time()
    prm, ai, sw = load_tenants()
    lat = _latency(prm)
    work = {name: float(np.mean([sum(lat.service_time(a.context_tokens, a.output_tokens) for a in t.attempts)
                                 for t in g])) for name, g in (("swegym", sw), ("agentinstruct", ai))}
    s = (f / work["swegym"]) / (f / work["swegym"] + (1 - f) / work["agentinstruct"])
    rng = np.random.default_rng(7)
    n_s = int(round(s * M))
    pick_s = rng.integers(0, len(sw), n_s)
    pick_a = rng.integers(0, len(ai), M - n_s)
    trajs = [sw[i] for i in pick_s] + [ai[i] for i in pick_a]
    tenant = np.array([1] * n_s + [0] * (M - n_s))  # 1 = SWE-Gym
    sys_prm = {**prm, "step_law": "empirical"}
    system = calibrated_system(trajs, lat, sys_prm, f"mt{f}")[0]
    opts = replace(_options(prm), grid=GRID)
    rate = rate_for_llm_utilization(system, rho)

    # classes from the same sample; shares within the combined workload
    cls = {}
    for run_level in (False, True):
        c_sw = classes_for(trajs[:n_s], lat, prm, False, run_level)
        c_ai = classes_for(trajs[n_s:], lat, prm, True, run_level)
        cls[run_level] = {"swegym": [replace(c, share=c.share * s) for c in c_sw],
                          "agentinstruct": [replace(c, share=c.share * (1 - s)) for c in c_ai]}

    pred = {"pooled": {}, "class": {}, "class+run": {}, "class+run+corr": {}}
    pooled = predict(system, rate, opts).p99
    for part in ("all", "swegym", "agentinstruct"):
        pred["pooled"][part] = pooled
        for name, rl in (("class", False), ("class+run", True)):
            cl = cls[rl]["swegym"] + cls[rl]["agentinstruct"] if part == "all" else cls[rl][part]
            pred[name][part] = ext_predict(system, cl, rate, opts)["p99"]
        cl = cls[True]["swegym"] + cls[True]["agentinstruct"] if part == "all" else cls[True][part]
        pred["class+run+corr"][part] = congestion_predict(system, cl, rate, opts)["p99"]

    tasks = _replay_tasks(trajs, lat)
    n = prm["n_tasks"]
    reps = {"all": [], "swegym": [], "agentinstruct": []}
    check = []
    for seed in range(prm["seeds"]):
        r = np.random.default_rng(10_000 + seed)
        arr = poisson_arrivals(r, rate, n)
        idx = r.integers(0, len(tasks), arr.size)
        sample = [tasks[i] for i in idx]
        res = replay_tagged(sample, arr, system.llm.servers, system.tool, seed=seed)
        ok = res[res[:, 3] == 1]
        ten = tenant[idx[ok[:, 0].astype(int)]]
        reps["all"].append(float(np.percentile(ok[:, 2], 99)))
        reps["swegym"].append(float(np.percentile(ok[ten == 1, 2], 99)))
        reps["agentinstruct"].append(float(np.percentile(ok[ten == 0, 2], 99)))
        if seed == 0:
            check.append(simulate_replay(sample, arr, system.llm.servers, system.tool, seed=seed).p99)
    replay = {k: float(np.mean(v)) for k, v in reps.items()}
    err = {m: {p: pred[m][p] / replay[p] - 1.0 for p in replay} for m in pred}
    return {"work_share_swegym": f, "task_share_swegym": s, "rho_llm": rho, "rate": rate,
            "llm_mean_service": system.llm.mean_service, "llm_cv": system.llm.cv,
            "tau2": {k: [c.tau2 for c in v] for k, v in cls[True].items()},
            "replay_p99": replay, "replay_p99_seeds": reps, "check_seed0": [reps["all"][0], check[0]],
            "pred_p99": pred, "error_p99": err, "seconds": time.time() - t0}


def main():
    t0 = time.time()
    jobs = [(f, rho) for f in WORK_SHARES for rho in RHOS]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(job, jobs))
    for r in res:
        print(r["work_share_swegym"], r["rho_llm"], "check", r["check_seed0"],
              {m: {p: round(100 * e) for p, e in v.items()} for m, v in r["error_p99"].items()})
    save(HERE / "out", "multitenant", {"rows": res}, {"M": M, "grid": [GRID.dt, GRID.n], "design": __doc__}, t0,
         ".venv/Scripts/python.exe ../EXT/multitenant.py")


if __name__ == "__main__":
    main()
