"""Shared helpers for the revision experiments. They reuse the authors' agentq code unchanged.

Every script must run from the folder that holds configs/ and data/ (the dataset paths in configs/ are
relative to it). In the public repository that is the repository root:
    python revision_experiments/<ID>/<script>.py
See revision_experiments/README.md.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import yaml

_REV = Path(__file__).resolve().parent
# private layout: code in revision_experiments/_repo; public repository: code in the parent folder
REPO = (_REV / "_repo" if (_REV / "_repo").is_dir() else _REV.parent)
REV = _REV
GEN = (_REV.parent / "SIMPAT" / "generated" if (_REV.parent / "SIMPAT").is_dir() else _REV / "generated")


def params(experiment: str, mode: str = "full") -> dict[str, Any]:
    """common + mode parameters of one experiment in configs/experiments.yaml (as the runner merges them)."""
    cfg = yaml.safe_load((REPO / "configs" / "experiments.yaml").read_text())
    e = cfg["experiments"][experiment]
    return {**(cfg.get("defaults", {}).get(mode) or {}), **(e.get("common") or {}), **(e.get(mode) or {})}


def save(out_dir: str | Path, name: str, results: dict[str, Any], prm: dict[str, Any], t0: float, cmd: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc = {
        "experiment": name,
        "command": cmd,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "params": prm,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform(), "processor": platform.processor()},
        "results": results,
    }
    path = out / f"{name}.json"
    path.write_text(json.dumps(doc, indent=1, default=float))
    return path
