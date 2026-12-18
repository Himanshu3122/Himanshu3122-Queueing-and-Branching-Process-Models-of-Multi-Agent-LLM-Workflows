#!/usr/bin/env bash
# Reproduce every EXT result and rebuild the manuscript tables. Run from the repository root
# (the folder that holds configs/ and data/).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
[ -x "$PY" ] || PY=python
for s in run_agentinstruct run_swegym run_mast wait_diagnosis capacity_planning rule_other_workloads \
         rule_arrival_error rule_ext_model run_congestion congestion_probe ca2_estimate run_ca2 \
         multitenant multitenant_reweight multitenant_seeds psa_backlog psa_closed; do
  echo "== $s"
  "$PY" "$HERE/$s.py" > "$HERE/$s.log" 2>&1
done
"$PY" "$HERE/summarize.py"
# verify_text_numbers.py needs the manuscript source, which is not part of the public repository
[ -f "$HERE/../../SIMPAT/main.tex" ] && "$PY" "$HERE/../verify_text_numbers.py" || true
