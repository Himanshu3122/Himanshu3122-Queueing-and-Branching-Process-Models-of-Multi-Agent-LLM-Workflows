# Loaded-engine replay on one rented GPU

Budget: about INR 700-800. Plan for about 3 GPU hours on one 24 GB card (RTX 4090 preferred,
L40S, A5000/A6000 or RTX 3090 also work). Check the hourly price shown before you start.

You upload three files (`gpu_replay.py`, `workload.json`, `run_gpu.sh`). The workload holds
only token counts from the public AgentInstruct data. Nothing from the manuscript goes to the GPU.

## 1. Account and credit
- Vast.ai (cheapest): https://vast.ai, sign up, Billing, add credit within your budget.
- or RunPod: https://www.runpod.io, sign up, Billing, add credit (check the minimum top-up).

## 2. Rent the machine
Vast.ai: Search / Templates, choose the **PyTorch (CUDA)** template with Jupyter. Filter:
1x RTX 4090, disk at least 60 GB, reliability above 98%. Sort by price, click **Rent**.

RunPod: Pods, Deploy, Community Cloud, RTX 4090, template **RunPod PyTorch**, container disk
60 GB or more. Deploy.

Billing starts now. Open the instance's **Jupyter** link, then **New, Terminal**.

## 3. Upload the files
In Jupyter's file browser click **Upload** and pick, from `revision_experiments/GPU/`:
`gpu_replay.py`, `workload.json`, `run_gpu.sh`.

## 4. Install vLLM (about 5 minutes)
```
pip install vllm
```

## 5. Start the whole run (about 2.5-3 hours, unattended)
```
nohup bash run_gpu.sh > run.log 2>&1 &
tail -f run.log
```
The script starts the server (the 15 GB model download takes 5-15 minutes), runs a 5-minute smoke
test, the calibration (about 30 minutes) and the load sweep (4 loads, at most about 31 minutes each).
You may close the browser: the run continues. Reopen Jupyter and run `tail -f run.log` to watch.

If the log says `SMOKE FAILED` or `server did not start`, send me the last 40 lines of `run.log`
and of `results/vllm_server.log` (`tail -40 results/vllm_server.log`) before spending more time.

## 6. Download and stop
When the log says `DONE`, download `results.tar.gz` in Jupyter (right-click, Download).
Put it in `revision_experiments/GPU/`. Then **stop and destroy/terminate the instance**:
storage keeps billing until you delete it.

If you must stop early, pack what exists first: `tar czf results.tar.gz results`.

## What the run measures
- `calib_single.csv`: single requests over prompt lengths 64-6000 and output lengths 1-256.
- `calib_ramp.csv`, `calib_meta.json`: closed-loop throughput at concurrency 1-256; saturation.
- `sweep_rhoXX_rep0.csv`: Poisson task arrivals at 30/60/80/90% of the saturation task rate.
  One row per LLM request, tool call and task, with send, first-token and finish times.
- `environment.txt`: GPU, driver, vLLM version and server command, for the paper.

The calibration files alone set the model's parameters; the sweep is used only for evaluation.

## What was run (Dec 16, 2026)
E2E Networks TIR container, vLLM v0.15.1 image, 1x NVIDIA A100-PCIE-40GB (on-demand), about 2 h 10 min,
387.83 credits. Started with `nohup bash run_gpu.sh > run.log 2>&1 &` after replacing `python` with
`python3` in run_gpu.sh (the image has no `python`). Raw output: results.tar.gz (extracted to extracted/).

## Analysis (laptop, no GPU)
From revision_experiments/_repo:
    .venv/Scripts/python.exe ../GPU/gpu_analysis.py   # -> GPU/out/gpu_analysis.json (about 2 min)
    .venv/Scripts/python.exe ../GPU/gpu_table.py      # -> SIMPAT/generated/rev_tab_gpu.tex
Paper: Section 6.12 (sec:gpu), Table tab:gpu. Text numbers checked in verify_text_numbers.py.
