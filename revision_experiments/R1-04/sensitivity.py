"""R1-04a, R1-04b, R1-12: sensitivity of the model-vs-replay p99 error to the assumed constants.

Varies one assumption at a time around the paper's setting (overhead 0.25 s, 0.2 ms per context token,
25 ms per output token, tool lognormal mean 1 s / CV 1.5, k_L = 8, k_T = 16):
  * fixed overhead: 0 s and 0.62 s (0.62 s = BurstGPT GPT-4 fitted overhead, real_burstgpt.json)
  * per context token: 0 and 0.1 ms (BurstGPT fits: -0.005 ms GPT-4, 0.097 ms ChatGPT)
  * tool service mean: 0.5 s and 2 s;  tool CV: 0.5 and 3
  * pool size: (k_L, k_T) = (4, 8), (16, 32), (32, 64)
Workloads KG and pooled (as the paper's decode sensitivity), rho_L in {0.5, 0.8}, both step laws,
reference = replay with Poisson arrivals, 4 seeds of 19,366 tasks (as real_validation).

Run (from revision_experiments/_repo):  .venv/Scripts/python.exe ../R1-04/sensitivity.py
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_rev import params as get_params, save  # noqa: E402

from agentq.experiments.real import _latency, _replay_tasks, _validate_point, _workloads, calibrated_system  # noqa: E402

BASE = get_params("real_validation_empirical")
VARIANTS = {
    "baseline": {},
    "overhead_0s": {"latency": {"overhead_s": 0.0}},
    "overhead_0.62s": {"latency": {"overhead_s": 0.62}},
    "prefill_0ms": {"latency": {"prefill_ms_per_token": 0.0}},
    "prefill_0.1ms": {"latency": {"prefill_ms_per_token": 0.1}},
    "tool_mean_0.5s": {"tool": {"mean_service": 0.5}},
    "tool_mean_2s": {"tool": {"mean_service": 2.0}},
    "tool_cv_0.5": {"tool": {"cv": 0.5}},
    "tool_cv_3": {"tool": {"cv": 3.0}},
    "k_4_8": {"llm_servers": 4, "tool": {"servers": 8}},
    "k_16_32": {"llm_servers": 16, "tool": {"servers": 32}},
    "k_32_64": {"llm_servers": 32, "tool": {"servers": 64}},
}
ENVS = ("kg", "mixed")
RHOS = (0.5, 0.8)


def job(args):
    label, env, law = args
    v = VARIANTS[label]
    prm = {**BASE, "step_law": law, "model_sim": False, "envs": [env]}
    prm["latency"] = {**BASE["latency"], **v.get("latency", {})}
    prm["tool"] = {**BASE["tool"], **v.get("tool", {})}
    prm["llm_servers"] = v.get("llm_servers", BASE["llm_servers"])
    lat = _latency(prm)
    trajs = _workloads(prm)[env]
    system, _ = calibrated_system(trajs, lat, prm, env)
    tasks = _replay_tasks(trajs, lat)
    rows = []
    for rho in RHOS:
        pt = _validate_point(system, tasks, {}, rho, prm)
        rows.append({"rho_llm": rho, "error_p99": pt["error"]["replay_poisson"]["p99"],
                     "error_mean": pt["error"]["replay_poisson"]["mean"],
                     "replay_p99": pt["references"]["replay_poisson"]["p99"], "model_p99": pt["model"]["p99"]})
    return label, env, law, rows


def main() -> None:
    t0 = time.time()
    jobs = [(lab, env, law) for lab in VARIANTS for env in ENVS for law in ("geometric", "empirical")]
    out: dict = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for label, env, law, rows in ex.map(job, jobs):
            out[f"{label}|{env}|{law}"] = rows
            print(label, env, law, [(r["rho_llm"], round(100 * r["error_p99"])) for r in rows], flush=True)
    save(Path(__file__).parent / "out", "sensitivity", out, {**BASE, "variants": VARIANTS, "envs": ENVS, "rhos": RHOS}, t0,
         ".venv/Scripts/python.exe ../R1-04/sensitivity.py")


if __name__ == "__main__":
    main()
