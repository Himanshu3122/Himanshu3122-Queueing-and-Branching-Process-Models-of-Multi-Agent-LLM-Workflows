"""Export the AgentInstruct trajectories as token counts only, for the GPU replay.

Run on the local machine, from revision_experiments/_repo:
    .venv/Scripts/python.exe ../GPU/export_workload.py

Writes ../GPU/workload.json: for each environment, a list of trajectories, each a list of
attempts [context_tokens, output_tokens, n_tool_calls]. No dialogue text is exported, only the
counts the paper already uses (cl100k_base tokens, as in agentq.datasets.agentinstruct).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_REV = HERE.parent
REPO = (_REV / "_repo" if (_REV / "_repo").is_dir() else _REV.parent)
sys.path.insert(0, str(REPO / "src"))

from agentq.datasets.agentinstruct import ENVIRONMENTS, load_agentinstruct  # noqa: E402


def main() -> None:
    data = load_agentinstruct(REPO / "data" / "raw" / "agentinstruct", ENVIRONMENTS)
    out = {
        "source": "zai-org/AgentInstruct (Zeng et al., 2023), parsed by agentq.datasets.agentinstruct",
        "tokenizer": "cl100k_base",
        "fields": ["context_tokens", "output_tokens", "n_tool_calls"],
        "envs": {
            env: [
                [[a.context_tokens, a.output_tokens, a.n_tool_calls] for a in t.attempts]
                for t in trajs
            ]
            for env, trajs in data.items()
        },
    }
    path = HERE / "workload.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    for env, trajs in out["envs"].items():
        n = sum(len(t) for t in trajs)
        mx = max(c + o for t in trajs for c, o, _ in t)
        print(f"{env:9s} {len(trajs):4d} trajectories {n:5d} calls  max tokens {mx}")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
