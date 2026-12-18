"""R1-19: check the model's LLM-pool wait assumption against the replay's measured waits.

The model (agentq.queueing) assumes: P(wait > 0) = Erlang-C, and a wait that is exponential given that it
is positive, with mean E[W]/C from the two-moment formula. This script replays real AgentInstruct
trajectories through the same FIFO pools as agentq.sim.replay.simulate_replay (same code, plus recording of
every LLM request's wait), and compares, per workload and rho_L:
  P(wait > 0), conditional mean wait, conditional CV (exponential: 1) and conditional p99 wait,
with the model's values. Poisson arrivals, 4 seeds of 19,366 tasks, k_L = 8, k_T = 16.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R1-19/wait_check.py
"""

from __future__ import annotations

import heapq
import math
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import params as get_params, save  # noqa: E402

from agentq.queueing import lognormal_params, wait_parameters  # noqa: E402
from agentq.experiments.real import _latency, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import pool_loads, rate_for_llm_utilization  # noqa: E402

PRM = get_params("real_validation_empirical")
RHOS = (0.5, 0.8, 0.9)


def replay_waits(tasks, arr, k_l, tool, seed=0, warmup_fraction=0.1):
    """simulate_replay with the LLM-pool wait of each request recorded (identical pool mechanics)."""
    rng = np.random.default_rng(seed)
    mu_t, sg_t = lognormal_params(tool.mean_service, tool.cv)
    events, seq = [], 0

    def push(t, kind, job):
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, job))

    for i, t in enumerate(arr):
        push(float(t), 0, i)
    busy = {1: 0, 2: 0}
    servers = {1: k_l, 2: tool.servers}
    queues = {1: deque(), 2: deque()}
    cursor = np.zeros(arr.size, dtype=np.int64)
    pending = np.zeros(arr.size, dtype=np.int64)
    waits = []  # (arrival time of task, wait)

    def duration(pool, job):
        return tasks[job][0][int(cursor[job])][0] if pool == 1 else float(rng.lognormal(mu_t, sg_t))

    def submit(pool, now, job):
        if busy[pool] < servers[pool]:
            busy[pool] += 1
            if pool == 1:
                waits.append((arr[job], 0.0))
            push(now + duration(pool, job), pool, job)
        else:
            queues[pool].append((job, now))

    def release(pool, now):
        busy[pool] -= 1
        if queues[pool]:
            job, t_in = queues[pool].popleft()
            busy[pool] += 1
            if pool == 1:
                waits.append((arr[job], now - t_in))
            push(now + duration(pool, job), pool, job)

    def next_attempt(now, job):
        if cursor[job] >= len(tasks[job][0]):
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
    w = np.array(waits)
    cut = arr[0] + warmup_fraction * (arr[-1] - arr[0])
    return w[w[:, 0] >= cut, 1]


def job(env):
    prm = {**PRM, "envs": [env]}
    lat = _latency(prm)
    trajs = _workloads(prm)[env]
    system, _ = calibrated_system(trajs, lat, prm, env)
    tasks = _replay_tasks(trajs, lat)
    rows = []
    for rho in RHOS:
        rate = rate_for_llm_utilization(system, rho)
        loads = pool_loads(system, rate)
        wp = wait_parameters(loads.llm_arrival_rate, system.llm.mean_service, system.llm.cv, system.llm.servers)
        all_w = []
        for seed in range(PRM["seeds"]):
            rng = np.random.default_rng(10_000 + seed)
            arr = poisson_arrivals(rng, rate, PRM["n_tasks"])
            sample = [tasks[i] for i in rng.integers(0, len(tasks), arr.size)]
            all_w.append(replay_waits(sample, arr, system.llm.servers, system.tool, seed=seed))
        w = np.concatenate(all_w)
        pos = w[w > 1e-12]
        rows.append({
            "rho_llm": rho,
            "replay": {"prob_wait": float((w > 1e-12).mean()), "cond_mean": float(pos.mean()) if pos.size else 0.0,
                       "cond_cv": float(pos.std() / pos.mean()) if pos.size else None,
                       "cond_p99": float(np.percentile(pos, 99)) if pos.size else 0.0, "n_requests": int(w.size)},
            "model": {"prob_wait": wp.prob_wait, "cond_mean": wp.conditional_mean, "cond_cv": 1.0,
                      "cond_p99": wp.conditional_mean * math.log(100.0)},
        })
        print(env, rho, rows[-1], flush=True)
    return env, rows


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        out = dict(ex.map(job, ["os", "db", "alfworld", "webshop", "kg", "mixed"]))
    save(Path(__file__).parent / "out", "wait_check", out, {**PRM, "rhos": RHOS}, t0,
         ".venv/Scripts/python.exe ../R1-19/wait_check.py")


if __name__ == "__main__":
    main()
