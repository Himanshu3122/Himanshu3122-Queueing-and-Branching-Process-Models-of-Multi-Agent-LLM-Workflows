"""Why the mean LLM-pool wait of Eq. (1) is too small (Table 11 / R1-19): measure the request stream.

Eq. (1) sets the arrival variability of the LLM pool to c_a^2 = 1 (Poisson). The requests of one task arrive
in sequence, so the request stream is a superposition of task-level bursts and need not be Poisson. This
script replays the real AgentInstruct trajectories (Poisson task arrivals, 4 seeds of 19,366 tasks,
k_L = 8, k_T = 16, the same FIFO pool mechanics as R1-19/wait_check.py) and records, at the LLM pool:
  * the squared CV of the request inter-arrival times (stationary-interval c_a^2),
  * the index of dispersion of request counts (IDC) in windows of 1, 10, 100 and 1000 mean LLM service times,
  * the squared CV of the LLM service times served,
  * the mean wait of all requests,
  * the dependence of the waits within a task: Dep_W = Var_r(mean wait of task r) / (Var(W) mean(1/n_r)),
    and the p99 of a task's total wait against the same waits shuffled across requests,
and computes the c_a^2 that would make Eq. (1) reproduce the replayed mean wait. It also gives the
asymptotic IDC of a compound-Poisson request stream, E[C^2]/E[C] with C the LLM calls of a task. Then it
re-evaluates the corrected model with c_a^2 at the LLM pool set to (i) the batch value E[C^2]/E[C] and
(ii) the replayed IDC at 100 mean service times and (iii) the c_a^2 that reproduces the replayed mean wait
(an oracle that shows how much of the p99 error the mean wait explains), keeping c_a^2 = 1 at the tool pool, and compares the
p99 with the stored replay (results/real/full/real_validation_empirical.json). This is a diagnosis: the
IDC values are measured on the replay that is also the reference.

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../EXT/wait_diagnosis.py
"""

from __future__ import annotations

import heapq
import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_rev import REPO, params as get_params, save  # noqa: E402

from agentq.experiments.paper import _options  # noqa: E402
from agentq.experiments.real import _latency, _replay_tasks, _workloads, calibrated_system  # noqa: E402
from agentq.model import predict  # noqa: E402
from agentq.queueing import lognormal_params, wait_parameters  # noqa: E402
from agentq.sim import poisson_arrivals  # noqa: E402
from agentq.structure import pool_loads, rate_for_llm_utilization  # noqa: E402

PRM = get_params("real_validation_empirical")
RHOS = (0.5, 0.8, 0.9)
WINDOWS = (1, 10, 100, 1000)  # in mean LLM service times


def replay_stream(tasks, arr, k_l, tool, seed=0, warmup_fraction=0.1):
    """Same pool mechanics as R1-19/wait_check.replay_waits; records (submit time, wait, service) per LLM request."""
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
    rec = []  # (task arrival, submit time, wait, service)

    def duration(pool, job):
        return tasks[job][0][int(cursor[job])][0] if pool == 1 else float(rng.lognormal(mu_t, sg_t))

    def start(pool, now, job, t_in):
        busy[pool] += 1
        d = duration(pool, job)
        if pool == 1:
            rec.append((arr[job], t_in, now - t_in, d))
        push(now + d, pool, job)

    def submit(pool, now, job):
        if busy[pool] < servers[pool]:
            start(pool, now, job, now)
        else:
            queues[pool].append((job, now))

    def release(pool, now):
        busy[pool] -= 1
        if queues[pool]:
            job, t_in = queues[pool].popleft()
            start(pool, now, job, t_in)

    def next_attempt(now, job):
        if cursor[job] < len(tasks[job][0]):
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
    r = np.array(rec)
    lo = arr[0] + warmup_fraction * (arr[-1] - arr[0])
    hi = arr[-1]
    return r[(r[:, 1] >= lo) & (r[:, 1] <= hi)]


def idc(times, width):
    edges = np.arange(times.min(), times.max(), width)
    if edges.size < 20:
        return None
    c = np.histogram(times, bins=edges)[0]
    return float(c.var(ddof=1) / c.mean())


def job(env):
    prm = {**PRM, "envs": [env]}
    lat = _latency(prm)
    trajs = _workloads(prm)[env]
    system, _ = calibrated_system(trajs, lat, prm, env)
    tasks = _replay_tasks(trajs, lat)
    opts = _options(prm)
    calls = np.array([len(t[0]) for t in tasks], float)
    batch = float((calls ** 2).mean() / calls.mean())
    stored = {r["rho_llm"]: r for r in json.loads((REPO / "results/real/full/real_validation_empirical.json")
                                                   .read_text())["results"]["environments"][env]["rows"]}
    es = system.llm.mean_service
    rows = []
    for rho in RHOS:
        rate = rate_for_llm_utilization(system, rho)
        loads = pool_loads(system, rate)
        lam, k = loads.llm_arrival_rate, system.llm.servers
        wp = wait_parameters(lam, es, system.llm.cv, k)
        sca, idcs, svc2, wmean, dep, twp = [], {w: [] for w in WINDOWS}, [], [], [], []
        for seed in range(PRM["seeds"]):
            rng = np.random.default_rng(10_000 + seed)
            arr = poisson_arrivals(rng, rate, PRM["n_tasks"])
            sample = [tasks[i] for i in rng.integers(0, len(tasks), arr.size)]
            r = replay_stream(sample, arr, k, system.tool, seed=seed)
            t = np.sort(r[:, 1])
            ia = np.diff(t)
            sca.append(ia.var() / ia.mean() ** 2)
            for w in WINDOWS:
                v = idc(t, w * es)
                if v is not None:
                    idcs[w].append(v)
            svc2.append(r[:, 3].var() / r[:, 3].mean() ** 2)
            wmean.append(r[:, 2].mean())
            # dependence of the waits within a task (the Dep. ratio of the MAST test, applied to waits) and the
            # p99 of a task's total wait against the same waits shuffled across requests (independent waits)
            _, inv, n_r = np.unique(r[:, 0], return_inverse=True, return_counts=True)
            tot = np.bincount(inv, weights=r[:, 2])
            keep = n_r >= 2
            dep.append(float(np.var(tot[keep] / n_r[keep], ddof=1) / (r[:, 2].var() * np.mean(1.0 / n_r[keep]))))
            shuf = np.bincount(inv, weights=np.random.default_rng(seed).permutation(r[:, 2]))
            twp.append((float(np.percentile(tot, 99)), float(np.percentile(shuf, 99))))
        w_rep = float(np.mean(wmean))
        base = wp.prob_wait / (k / es - lam)  # E[W] = base * (ca2 + cs2) / 2
        cs2 = system.llm.cv ** 2
        idc100 = float(np.mean(idcs[100])) if idcs[100] else None
        ref = stored[rho]["references"]["replay_poisson"]["p99"][0]
        needed = float(2.0 * w_rep / base - cs2)
        pred = {}
        for name, ca2 in (("ca2_1", 1.0), ("ca2_batch", batch), ("ca2_idc100", idc100), ("ca2_needed", needed)):
            if ca2 is None:
                continue
            p = predict(system, rate, _options(prm, ca2=float(ca2), tool_ca2=1.0))
            pred[name] = {"ca2": float(ca2), "p99": p.p99, "error_p99": p.p99 / ref - 1.0}
        rows.append({
            "rho_llm": rho, "replay_p99": ref, "model_p99_stored": stored[rho]["model"]["p99"],
            "interarrival_scv": float(np.mean(sca)),
            "idc": {str(w): (float(np.mean(v)) if v else None) for w, v in idcs.items()},
            "service_scv_replay": float(np.mean(svc2)), "service_scv_model": cs2,
            "mean_wait_replay": w_rep, "mean_wait_eq1": base * (1.0 + cs2) / 2.0,
            "ca2_needed": float(2.0 * w_rep / base - cs2),
            "batch_ca2": batch, "pred": pred, "wait_dep": float(np.mean(dep)),
            "task_wait_p99": float(np.mean([a for a, _ in twp])), "task_wait_p99_shuffled": float(np.mean([b for _, b in twp])),
        })
        print(env, rho, {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rows[-1].items() if k_ != "pred"},
              {n: round(100 * x["error_p99"], 1) for n, x in pred.items()}, flush=True)
    _ = opts
    return env, rows


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        out = dict(ex.map(job, ["os", "db", "alfworld", "webshop", "kg", "mixed"]))
    save(HERE / "out", "wait_diagnosis", out, {**PRM, "rhos": RHOS, "windows_in_mean_service": WINDOWS, "design": __doc__},
         t0, ".venv/Scripts/python.exe ../EXT/wait_diagnosis.py")


if __name__ == "__main__":
    main()
