# EXT: author-initiated extensions of the revision

These scripts produce the extension analyses of the revised manuscript (service classes, run factor, congestion correction, arrival variability, screening rule, multi-tenant pools and the PSA server). Every script reads the public datasets through the `agentq` package of this repository, writes one JSON file to `out/` with its command, parameters, elapsed time and software versions, and prints a short summary. None of them needs a GPU.

## Reproduce everything

From the repository root, with the project's virtual environment:

```
bash revision_experiments/EXT/run_all.sh
```

The script runs the steps below in dependency order and then rebuilds the manuscript tables (`revision_experiments/generated/rev_tab_*.tex`) with `summarize.py`. On a 14-core Windows laptop (Python 3.12, numpy 2.5, scipy 1.18) the whole chain takes about 4.5 hours; the elapsed time of each step is stored in its output file.

| Step | Script | Output (`out/`) | Paper | About |
|---|---|---|---|---|
| 1 | `run_agentinstruct.py` | `ext_agentinstruct.json` | Sec. 6.7, Table tab:ext | 3 min |
| 2 | `run_swegym.py` | `ext_swegym.json` | Sec. 6.7, Table tab:ext | 4 min |
| 3 | `run_mast.py` | `ext_mast.json` | Sec. 6.7, Table tab:ext-mast | 2 min |
| 4 | `wait_diagnosis.py` | `wait_diagnosis.json` | Sec. 6.8, Table tab:waitdiag | 1 min |
| 5 | `capacity_planning.py` | `capacity_planning.json` | Sec. 6.11, Table tab:capacity | 3 min |
| 6 | `rule_other_workloads.py` | `rule_other_workloads.json` | Sec. 6.10 | 5 min |
| 7 | `rule_arrival_error.py` | `rule_arrival_error.json` | Sec. 6.10, Table tab:rule-other | 3 min |
| 8 | `rule_ext_model.py` | `rule_ext_model.json` | Sec. 6.10, Table tab:rule-other | 1 min |
| 9 | `run_congestion.py` | `congestion.json` | Sec. 6.8, Table tab:congestion; capacity column Corr. | 77 min |
| 10 | `congestion_probe.py` | `congestion_probe.json` | Sec. 6.8 (predicted against replayed Dep_W) | <1 min |
| 11 | `ca2_estimate.py` | `ca2_estimate.json` | Sec. 6.8 (arrival variability from zero-load streams) | <1 min |
| 12 | `run_ca2.py` | `run_ca2.json` | Sec. 6.8, Table tab:congestion | see file |
| 13 | `multitenant.py` | `multitenant.json` | Sec. 6.9 (predictions and 3 replay seeds) | 68 min |
| 14 | `multitenant_reweight.py` | `multitenant_reweight.json` | Sec. 6.9 (observed-success weights) | 16 min |
| 15 | `multitenant_seeds.py` | `multitenant_seeds.json` | Sec. 6.9, Table tab:multitenant (10 seeds) | <1 min |
| 16 | `psa_backlog.py` | `psa_backlog.json` | Sec. 6.10, Table tab:psa | 21 min |
| 17 | `psa_closed.py` | `psa_closed.json` | Sec. 6.10, Table tab:psa | see file |
| 18 | `summarize.py` | `summary.json`, `generated/rev_tab_*.tex` | all tables above | <1 min |

Modules used by the scripts: `ext_model.py` (service classes, run-level factor; its `self_test` reproduces `agentq.model.predict`), `congestion.py` (correlated waits; `correlate=False` reproduces the model exactly).

## Files kept for the record

- `out/psa_backlog.buggy-scale.json`: a first run of step 16 with a wrong time scale (each trace minute was stretched by the full hour's request count instead of the replay's task count). It was discarded and is not used in the paper.
- `out/multitenant_seeds.perseed-only.json`: a first run of step 15 that stored only per-seed percentiles; step 15 now also pools the tasks of all seeds.

## Checks

`../verify_text_numbers.py` checks that every number typed in the manuscript text for these results equals the value in these output files.
