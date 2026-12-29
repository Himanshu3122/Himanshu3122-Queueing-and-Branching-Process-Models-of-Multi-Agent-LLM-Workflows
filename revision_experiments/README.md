# revision_experiments

Scripts, raw outputs and generated tables for the additional analyses in the manuscript. Every script reuses the `agentq` package of this repository unchanged and reads the same public datasets (see the main README for downloading them). The folder names are internal analysis IDs. They are kept because the scripts, logs and output files refer to them.

## Layout

| Folder | What it contains | Tables (LaTeX label) |
|---|---|---|
| `A_existing/` | Tables built from the stored result files in `results/real/full/`, with no new simulation; revised step-count, MAST and SWE-Gym tables | `tab:steps`, `tab:failures`, `tab:aic`, `tab:decomp`, `tab:fanout`, `tab:mooncake`, `tab:rule`, `tab:swegym-replay`, `tab:azure2023` |
| `R1-01/` | Held-out evaluation on AgentInstruct (5 random 50/50 splits per workload) | `tab:heldout` |
| `R1-02/` | Bootstrap intervals, the within-run dependence ratio and held-out splits of the MAST zero-load test | `tab:mast` |
| `R1-04/` | Sensitivity of the p99 error to the assumed constants | `tab:sensitivity` |
| `R1-19/` | The model's LLM-pool wait against the waits recorded in the replay | `tab:wait` |
| `R1-20/` | Simple baselines and runtime | `tab:baselines` |
| `R2-02/` | LLM calls per success under several calibrations, against SWE-Gym measurements | `tab:cost` |
| `R2-06/` | Screening rule on held-out hours; index of dispersion as a predictor | `tab:rule-heldout` |
| `R3-04/` | Heavy-tail test on measured service times | in the text |
| `R3-08/` | Counterfactual replays (order, class and pooling of service times) | `tab:structure` |
| `EXT/` | Extensions: service classes, run factor, congestion correction, arrival variability, screening rule on other workloads, capacity planning, multi-tenant pools, PSA server. See `EXT/README.md` | `tab:ext`, `tab:ext-mast`, `tab:waitdiag`, `tab:congestion`, `tab:rule-other`, `tab:capacity`, `tab:multitenant`, `tab:psa` |
| `RV2/` | Robustness runs: 12 seeds, larger pools, added service-time noise, the congestion correction outside the calibrated setup, and the screening rule at other pool sizes | `tab:r2seeds`, `tab:r2pools`, `tab:r2noise`, `tab:r2isolated`, `tab:r2rulepools` |
| `RV3/` | `wording_checks.py`: numbers behind statements of the text that no table gives (variance added by the congestion factor, dependence of exit-only failures, all against resolved SWE-Gym runs, replay half-widths, distinct arrival hours). `arrivals_and_failures.py`: busiest-minute ratio and arrival error of the Azure 2023 and Mooncake hours, and failure rates after shuffling the attempts within each run. No new simulation | in the text |
| `RV4/` | `matched_runs.py`: SWE-Gym replays in which every run is counted and not only the resolved ones, in sample and on held-out halves, and the screening-rule points by rule value. `summarize.py`: the tables and the mean request times per environment on the A100. About 14 minutes with 6 processes | `tab:matched`, `tab:minutes` |
| `GPU/` | vLLM 0.15.1 load runs: run 1 on one A100 40 GB, run 2 (blind test) on one V100 32 GB. Run scripts, workloads, the fixed predictions with their SHA-256 hashes, raw results and analysis. See `GPU/RUN_ON_GPU.md` and `GPU/RUN_ON_GPU2.md` | `tab:gpu`, `tab:gpu2` |
| `generated/` | The generated LaTeX tables, figure data and number macros (`rev_*`) as used in the manuscript | |

Each experiment writes JSON files to its `out/` folder. Each file records the command, parameters, elapsed time and software versions. The `*.log` files hold the console output of the runs.

## Running

Run every script from the repository root (the folder that holds `configs/` and `data/`), because the dataset paths in `configs/` are relative to it:

```
python revision_experiments/R1-01/heldout_agentinstruct.py
python revision_experiments/R1-01/summarize.py
```

Some docstrings still give the command for the authors' local layout (`cd revision_experiments/_repo`, then `python ../<ID>/<script>.py`). From the repository root the same script is `python revision_experiments/<ID>/<script>.py`. The paths in `common_rev.py` and the `summarize.py` scripts detect both layouts. In this repository the tables are written to `revision_experiments/generated/`.

To rerun all extensions in dependency order (about 4.5 hours on a 14-core laptop, no GPU):

```
bash revision_experiments/EXT/run_all.sh
```

The GPU runs need a vLLM server on a GPU. `GPU/RUN_ON_GPU.md` and `GPU/RUN_ON_GPU2.md` give the steps. Their analysis scripts (`gpu_analysis.py`, `gpu_analysis2.py`, `gpu_loaddep.py`, `gpu_table.py`, `gpu_table2.py`) run on a laptop from the stored raw results in `GPU/extracted/` and `GPU/run2_results/`.

`verify_text_numbers.py` checks the numbers typed in the manuscript text against these result files. It needs the manuscript source, which is not part of this repository.
