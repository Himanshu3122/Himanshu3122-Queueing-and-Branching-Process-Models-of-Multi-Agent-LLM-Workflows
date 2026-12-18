# Second GPU run (one V100 32 GB, E2E Networks TIR)

Upload these four files to the container's home folder (JupyterLab file browser):

    gpu_replay.py   run_gpu2.sh   workload.json   workload_swegym.json

Start (JupyterLab terminal):

    nohup bash run_gpu2.sh > run2.log 2>&1 &
    tail -f run2.log

Container: the same vLLM image as run 1 (vLLM v0.15.1), one NVIDIA V100 32 GB (INR 100/h; the A100
could not be launched with the credit available), disk of at least 50 GB. vLLM runs in float16
(`--dtype half`), because the V100 has no bfloat16.

| Stage | What | About |
|---|---|---|
| S1 | Qwen2.5-7B, 8k: smoke test, AgentInstruct calibration | 45 min |
| S2 | Qwen2.5-3B, 8k: smoke test, AgentInstruct calibration | 35 min |
| S3 | Qwen2.5-7B, 32k: smoke test, SWE-Gym calibration; writes `calib_pack.tar.gz` | 45 min |
| S4 | 7B: calibration repeated, then waits for `predictions_ai7b.json`; sweep 30/60/80/90%, capacity test at 3 rates, second sweep | 3.5 h |
| S5 | 3B: waits for `predictions_ai3b.json`; sweep 30/60/80/90% | 1.3 h |
| S6 | 7B, 32k: waits for `predictions_sw7b.json`; SWE-Gym sweep 50/80/90% | 2.5 h |

Total about 10 to 11 hours, about INR 1,050 to 1,100.

When the log says `DOWNLOAD calib_pack.tar.gz`: download it and send it. Locally:

    cd revision_experiments/GPU && mkdir run2_calib && tar xzf calib_pack.tar.gz -C run2_calib
    cd ../_repo
    .venv/Scripts/python.exe ../GPU/gpu_predict.py ai7b
    .venv/Scripts/python.exe ../GPU/gpu_predict.py ai3b
    .venv/Scripts/python.exe ../GPU/gpu_predict.py sw7b

Upload `predictions_ai7b.json`, `predictions_ai3b.json` and `predictions_sw7b.json` to the
container's home folder while S4 repeats the calibration. S4, S5 and S6 log the SHA-256 of each file (`PREDICTIONS FIXED`) before their first request;
the same hashes are printed locally by gpu_predict.py.

If the connection drops, start the same command again: finished stages are skipped
(`results2/.done_*`). At the end, download `results2.tar.gz`, then delete the container.

The predictions, the capacity-test rule and the evaluation rule are written in gpu_predict.py and
copied into each predictions file before any sweep of the new configurations is run.
