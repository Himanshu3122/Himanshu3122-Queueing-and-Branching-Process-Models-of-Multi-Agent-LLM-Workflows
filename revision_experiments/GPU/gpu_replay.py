"""Replay AgentInstruct workflows against a running vLLM server and record per-request timestamps.

Each recorded LLM call is sent to vLLM's OpenAI-compatible /v1/completions endpoint as a prompt of
exactly `context_tokens` random token ids, with max_tokens = min_tokens = `output_tokens` and
ignore_eos, so the GPU does the work of the recorded call. Tool calls are client-side waits drawn
from the paper's tool law (lognormal, mean 1 s, CV 1.5) on a pool of 16 workers (asyncio
semaphore). Steps of a task run sequentially, as in the paper's model.

Modes (run on the GPU machine, in this order):
  smoke   about 5 minutes: 20 single requests and 30 tasks at low load; checks the whole pipeline
  calib   single requests over a length grid (prefill and decode cost), then a closed-loop
          concurrency ramp (saturation throughput); about 30-40 minutes
  sweep   Poisson task arrivals at fractions of the measured saturation task rate; each level
          stops at --tasks tasks or --max-minutes, whichever comes first
  rates   Poisson task arrivals at the absolute task rates given by --rates (capacity test)

--wait-for FILE (sweep, rates): wait until FILE exists, log its SHA-256 and copy it into --out
before any request is sent; used to fix model predictions before the measurement.
Run 2 additions: a `traj` column (index of the recorded trajectory), --grid-ctx/--grid-out,
--ramp-levels, per-repetition sweep meta files. The script of the first run is gpu_replay.run1.py.

Outputs go to --out (default results/): one CSV per run with one row per request, plus a JSON
with the run settings. Nothing is uploaded anywhere.

Requires only Python 3.9+ and aiohttp (installed with vLLM).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import shutil
import json
import math
import random
import time
from pathlib import Path

import aiohttp

TOOL_MEAN, TOOL_CV, TOOL_WORKERS = 1.0, 1.5, 16
VOCAB_LO, VOCAB_HI = 1000, 30000  # ordinary token ids, away from special tokens


# ----------------------------------------------------------------------------- workload
def load_workload(path: Path, envs: list[str]) -> list[list[list[int]]]:
    data = json.loads(path.read_text())["envs"]
    tasks = []
    for env in envs:
        tasks.extend(data[env])
    return tasks


def wait_for(path_str: str, out: Path) -> dict:
    p = Path(path_str)
    t0 = time.time()
    while not p.exists():
        if int(time.time() - t0) % 600 < 30:
            print(f"  waiting for {p} (upload it to this folder) ...", flush=True)
        time.sleep(30)
    time.sleep(5)  # let an upload finish writing
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    shutil.copy(p, out / p.name)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"  PREDICTIONS FIXED: {p.name} sha256={digest} at {stamp}", flush=True)
    return {"file": p.name, "sha256": digest, "found_at": stamp}


def tool_time(rng: random.Random) -> float:
    s2 = math.log(1.0 + TOOL_CV**2)
    mu = math.log(TOOL_MEAN) - s2 / 2.0
    return rng.lognormvariate(mu, math.sqrt(s2))


# ----------------------------------------------------------------------------- one request
async def llm_call(session, url, model, ctx, out, rng, max_len):
    ctx = max(1, min(ctx, max_len - out - 8))
    prompt = [rng.randint(VOCAB_LO, VOCAB_HI) for _ in range(ctx)]
    body = {
        "model": model, "prompt": prompt, "max_tokens": int(out), "min_tokens": int(out),
        "ignore_eos": True, "temperature": 0.0, "stream": True,
    }
    t0 = time.perf_counter()
    t_first, n_chunks, ok = None, 0, True
    try:
        async with session.post(url, json=body) as resp:
            if resp.status != 200:
                ok = False
                await resp.read()
            else:
                async for raw in resp.content:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    if t_first is None:
                        t_first = time.perf_counter()
                    n_chunks += 1
    except Exception:  # noqa: BLE001  - recorded as a failed request
        ok = False
    t1 = time.perf_counter()
    return {"ctx": ctx, "out": out, "t_send": t0, "t_first": t_first if t_first else t1,
            "t_done": t1, "chunks": n_chunks, "ok": ok}


# ----------------------------------------------------------------------------- one task
async def run_task(task_id, traj, attempts, session, url, model, rng, tool_sem, rows, t_ref, max_len):
    t_arr = time.perf_counter()
    for j, (ctx, out, ntool) in enumerate(attempts):
        r = await llm_call(session, url, model, ctx, out, rng, max_len)
        r.update(task=task_id, traj=traj, call=j, kind="llm")
        rows.append(r)
        if ntool:
            t_q = time.perf_counter()
            async with tool_sem:
                t_s = time.perf_counter()
                await asyncio.sleep(tool_time(rng))
            rows.append({"task": task_id, "traj": traj, "call": j, "kind": "tool", "ctx": 0, "out": 0,
                         "t_send": t_q, "t_first": t_s, "t_done": time.perf_counter(),
                         "chunks": 0, "ok": True})
    rows.append({"task": task_id, "traj": traj, "call": -1, "kind": "task", "ctx": len(attempts), "out": 0,
                 "t_send": t_arr, "t_first": t_arr, "t_done": time.perf_counter(),
                 "chunks": 0, "ok": True})


def write_rows(path: Path, rows: list[dict], t_ref: float):
    keys = ["task", "traj", "call", "kind", "ctx", "out", "t_send", "t_first", "t_done", "chunks", "ok"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            r = dict(r)
            for k in ("t_send", "t_first", "t_done"):
                r[k] = f"{r[k] - t_ref:.6f}"
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"  wrote {path} ({len(rows)} rows)")


# ----------------------------------------------------------------------------- open-loop sweep
async def open_loop(args, tasks, rate, n_tasks, max_minutes, seed, tag):
    rng = random.Random(seed)
    order = [rng.randrange(len(tasks)) for _ in range(n_tasks)]
    rows: list[dict] = []
    tool_sem = asyncio.Semaphore(TOOL_WORKERS)
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None)
    t_ref = time.perf_counter()
    deadline = t_ref + 60.0 * max_minutes
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        running = []
        t_next = t_ref
        for i, ti in enumerate(order):
            t_next += rng.expovariate(rate)
            now = time.perf_counter()
            if t_next > deadline:
                print(f"  {tag}: time cap reached after {i} arrivals")
                break
            if t_next > now:
                await asyncio.sleep(t_next - now)
            running.append(asyncio.create_task(run_task(
                i, ti, tasks[ti], s, args.url, args.model, random.Random(seed * 100003 + i),
                tool_sem, rows, t_ref, args.max_len)))
        # let tasks already in the system finish, but never past 1.25x the cap
        rest = max(30.0, deadline + 0.25 * 60.0 * max_minutes - time.perf_counter())
        done, pending = await asyncio.wait(running, timeout=rest) if running else (set(), set())
        for p in pending:
            p.cancel()
        if pending:
            print(f"  {tag}: {len(pending)} unfinished tasks cancelled (recorded as missing)")
    write_rows(Path(args.out) / f"{tag}.csv", rows, t_ref)
    return rows


# ----------------------------------------------------------------------------- calibration
async def single_grid(args, tag):
    rows = []
    rng = random.Random(1)
    grid_ctx = args.grid_ctx
    grid_out = args.grid_out
    reps = 1 if args.mode == "smoke" else 3
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        for _ in range(reps):
            for c in grid_ctx:
                for o in grid_out:
                    r = await llm_call(s, args.url, args.model, c, o, rng, args.max_len)
                    r.update(task=-1, call=-1, kind="single")
                    rows.append(r)
            if args.mode == "smoke":
                break
    t_ref = rows[0]["t_send"] if rows else 0.0
    write_rows(Path(args.out) / f"{tag}.csv", rows, t_ref)
    return rows


async def closed_ramp(args, tasks, levels, seconds, tag):
    """Closed loop: `n` concurrent workers each sending recorded calls back to back (no tools)."""
    calls = [a for t in tasks for a in t]
    rows, summary = [], []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=None)) as s:
        t_ref = time.perf_counter()
        for n in levels:
            stop = time.perf_counter() + seconds
            level_rows: list[dict] = []

            async def worker(w):
                rng = random.Random(n * 1000 + w)
                while time.perf_counter() < stop:
                    c, o, _ = calls[rng.randrange(len(calls))]
                    r = await llm_call(s, args.url, args.model, c, o, rng, args.max_len)
                    r.update(task=n, call=w, kind="ramp")
                    level_rows.append(r)

            t0 = time.perf_counter()
            await asyncio.gather(*(worker(w) for w in range(n)))
            el = time.perf_counter() - t0
            good = [r for r in level_rows if r["ok"]]
            thr = len(good) / el
            lat = sorted(r["t_done"] - r["t_send"] for r in good)
            p50 = lat[len(lat) // 2] if lat else float("nan")
            summary.append({"concurrency": n, "req_per_s": thr, "p50_s": p50, "n": len(good)})
            print(f"  ramp n={n:4d}: {thr:7.2f} req/s, p50 {p50:6.2f} s ({len(good)} requests)")
            rows.extend(level_rows)
    write_rows(Path(args.out) / f"{tag}.csv", rows, t_ref)
    return summary


# ----------------------------------------------------------------------------- main
def mean_calls(tasks):
    return sum(len(t) for t in tasks) / len(tasks)


async def main_async(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_workload(Path(args.workload), args.envs)
    meta = {"args": vars(args), "n_tasks_in_pool": len(tasks), "mean_calls_per_task": mean_calls(tasks),
            "tool": {"mean": TOOL_MEAN, "cv": TOOL_CV, "workers": TOOL_WORKERS},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    if args.mode == "smoke":
        print("smoke: single requests")
        await single_grid(args, "smoke_single")
        print("smoke: 30 tasks at 0.1 tasks/s")
        rows = await open_loop(args, tasks, 0.1, 30, 5.0, 7, "smoke_tasks")
        bad = sum(1 for r in rows if r["kind"] == "llm" and not r["ok"])
        done = sum(1 for r in rows if r["kind"] == "task")
        print(f"smoke: {done} tasks finished, {bad} failed requests")
        if bad or done == 0:
            print("SMOKE FAILED: check the server log before going on")
            raise SystemExit(1)

    elif args.mode == "calib":
        print("calib: single-request grid")
        await single_grid(args, "calib_single")
        print("calib: concurrency ramp")
        levels = args.ramp_levels
        summary = await closed_ramp(args, tasks, levels, args.ramp_seconds, "calib_ramp")
        sat = max(r["req_per_s"] for r in summary)
        meta.update(ramp=summary, sat_req_per_s=sat, sat_task_rate=sat / mean_calls(tasks))
        print(f"calib: saturation {sat:.2f} req/s = {sat / mean_calls(tasks):.4f} tasks/s")

    elif args.mode == "sweep":
        if args.wait_for:
            meta["predictions"] = wait_for(args.wait_for, out)
        cal = json.loads((out / "calib_meta.json").read_text())
        lam_max = cal["sat_task_rate"]
        meta["sat_task_rate"] = lam_max
        for rho in args.levels:
            lam = rho * lam_max
            tag = f"sweep_rho{int(round(100 * rho)):02d}_rep{args.rep}"
            print(f"sweep: rho={rho:.2f}, {lam:.4f} tasks/s, up to {args.tasks} tasks or {args.max_minutes} min")
            await open_loop(args, tasks, lam, args.tasks, args.max_minutes, 1000 * args.rep + int(100 * rho), tag)

    elif args.mode == "rates":
        if args.wait_for:
            meta["predictions"] = wait_for(args.wait_for, out)
            rates = json.loads((out / Path(args.wait_for).name).read_text()).get("capacity_test_rates")
            if rates and not args.rates:
                args.rates = rates
        for i, lam in enumerate(args.rates):
            tag = f"rate{i}_rep{args.rep}"
            print(f"rates: {lam:.4f} tasks/s, up to {args.tasks} tasks or {args.max_minutes} min")
            await open_loop(args, tasks, lam, args.tasks, args.max_minutes, 5000 + 1000 * args.rep + i, tag)

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    name = f"{args.mode}_meta.json" if args.mode in ("smoke", "calib") else f"{args.mode}_meta_rep{args.rep}.json"
    (out / name).write_text(json.dumps(meta, indent=1))
    print(f"wrote {out / name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["smoke", "calib", "sweep", "rates"])
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--workload", default="workload.json")
    p.add_argument("--envs", nargs="+", default=["os", "db", "alfworld", "webshop", "kg"])
    p.add_argument("--out", default="results")
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--ramp-seconds", type=float, default=90.0)
    p.add_argument("--levels", type=float, nargs="+", default=[0.3, 0.6, 0.8, 0.9])
    p.add_argument("--tasks", type=int, default=1500)
    p.add_argument("--max-minutes", type=float, default=25.0)
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--grid-ctx", type=int, nargs="+", default=[64, 256, 512, 1024, 2048, 4096, 6000])
    p.add_argument("--grid-out", type=int, nargs="+", default=[1, 16, 64, 256])
    p.add_argument("--ramp-levels", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--rates", type=float, nargs="*", default=[])
    p.add_argument("--wait-for", default="")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
