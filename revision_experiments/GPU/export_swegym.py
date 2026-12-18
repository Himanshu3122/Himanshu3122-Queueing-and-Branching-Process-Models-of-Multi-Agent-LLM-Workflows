"""Export the SWE-Gym GPT-4o runs as token counts only, for the second GPU run (workload A3).

Run on the local machine, from revision_experiments/_repo:
    .venv/Scripts/python.exe ../GPU/export_swegym.py

Writes ../GPU/workload_swegym.json in the format of workload.json: for each run, a list of attempts
[context_tokens, output_tokens, n_tool_calls], plus the run's `resolved` flag. No text is exported.

Qwen2.5-7B-Instruct serves at most 32,768 tokens, so each call is capped exactly as gpu_replay.py
would cap it (context = min(context, MAX_LEN - output - 8)); the model is calibrated on the same capped
counts (gpu_predict.py), so measurement and prediction see the same workload. The share of capped calls
and of capped tokens is written to the file and printed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_rev import params as get_params  # noqa: E402

from agentq.experiments.real import _workloads  # noqa: E402

MAX_LEN = 32768
ENV = "gpt-4o"


def cap(ctx: int, out: int) -> int:
    return max(1, min(ctx, MAX_LEN - out - 8))


def main() -> None:
    prm = get_params("real_validation_swegym_empirical")
    prm["envs"] = [ENV]
    trajs = _workloads(prm)[ENV]
    runs, resolved, n_calls, n_capped, tok_raw, tok_sent = [], [], 0, 0, 0, 0
    for t in trajs:
        att = []
        for a in t.attempts:
            c = cap(a.context_tokens, a.output_tokens)
            n_calls += 1
            n_capped += c < a.context_tokens
            tok_raw += a.context_tokens
            tok_sent += c
            att.append([c, a.output_tokens, a.n_tool_calls])
        runs.append(att)
        resolved.append(bool(t.success))
    out = {
        "source": "SWE-Gym OpenHands runs (Pan et al., 2025), GPT-4o, parsed by agentq.datasets.swegym",
        "tokenizer": "cl100k_base",
        "fields": ["context_tokens", "output_tokens", "n_tool_calls"],
        "max_len": MAX_LEN,
        "capping": {"calls": n_calls, "capped_calls": n_capped, "capped_call_share": n_capped / n_calls,
                    "context_tokens_raw": tok_raw, "context_tokens_sent": tok_sent},
        "envs": {ENV: runs},
        "resolved": {ENV: resolved},
    }
    path = HERE / "workload_swegym.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{ENV}: {len(runs)} runs, {n_calls} calls, {n_capped} capped ({100 * n_capped / n_calls:.1f}%), "
          f"context tokens kept {100 * tok_sent / tok_raw:.1f}%, resolved {sum(resolved)}")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
