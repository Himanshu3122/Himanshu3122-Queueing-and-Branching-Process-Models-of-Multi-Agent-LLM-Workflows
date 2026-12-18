#!/usr/bin/env bash
# Second GPU run, on one NVIDIA V100 32 GB (a second GPU type; run 1 used an A100 40 GB).
# The V100 has no bfloat16, so vLLM runs in float16 (--dtype half). Six stages; a finished stage is
# skipped if the script is started again (marker files results2/.done_<stage>).
#
#   S1 ai7b_calib   Qwen2.5-7B, 8k context: smoke test, calibration on AgentInstruct
#   S2 ai3b_calib   Qwen2.5-3B, 8k context: smoke test, calibration on AgentInstruct
#   S3 sw7b_calib   Qwen2.5-7B, 32k context: smoke test, calibration on SWE-Gym token counts
#                   -> writes calib_pack.tar.gz: DOWNLOAD IT and send it for the predictions
#   S4 ai7b_sweep   calibration repeated (stability check, while the predictions are made), then waits
#                   for predictions_ai7b.json, logs its SHA-256, load sweep, capacity test, second sweep
#   S5 ai3b_sweep   waits for predictions_ai3b.json, logs its SHA-256, load sweep
#   S6 sw7b_sweep   waits for predictions_sw7b.json, logs its SHA-256, SWE-Gym load sweep
#   -> results2.tar.gz: download it, then delete the container.
#
# Usage, in the folder holding this script, gpu_replay.py, workload.json and workload_swegym.json:
#   nohup bash run_gpu2.sh > run2.log 2>&1 &
#   tail -f run2.log
set -u
PY=${PY:-$(command -v python3 || command -v python)}
M7=${M7:-Qwen/Qwen2.5-7B-Instruct}
M3=${M3:-Qwen/Qwen2.5-3B-Instruct}
VLLM_EXTRA=${VLLM_EXTRA:---dtype half}
R=results2
mkdir -p $R/ai7b $R/ai7b_recal $R/ai3b $R/sw7b

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
done_() { [ -f "$R/.done_$1" ]; }
mark() { touch "$R/.done_$1"; log "stage $1 finished"; }

stop_server() {
  pkill -f "vllm serve" 2>/dev/null
  for i in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    pgrep -f "vllm serve" > /dev/null || { [ "${used:-0}" -lt 2000 ] && return 0; }
    sleep 5
  done
  pkill -9 -f "vllm serve" 2>/dev/null; sleep 10
}

start_server() {  # $1 model, $2 max-model-len, $3 log tag
  stop_server
  log "starting vLLM: $1, max-model-len $2, extra: $VLLM_EXTRA"
  echo "vllm serve $1 --max-model-len $2 --gpu-memory-utilization 0.90 --no-enable-prefix-caching $VLLM_EXTRA" >> $R/environment.txt
  nohup vllm serve "$1" --max-model-len "$2" --gpu-memory-utilization 0.90 \
    --no-enable-prefix-caching $VLLM_EXTRA > "$R/vllm_$3.log" 2>&1 &
  for i in $(seq 1 180); do            # up to 30 min for download and load
    curl -s http://127.0.0.1:8000/v1/models > /dev/null && { log "server up"; return 0; }
    pgrep -f "vllm serve" > /dev/null || { log "vLLM exited; last lines of $R/vllm_$3.log:"; tail -25 "$R/vllm_$3.log"; exit 1; }
    sleep 10
  done
  log "server did not start; see $R/vllm_$3.log"; exit 1
}

{ nvidia-smi; $PY -c "import vllm,sys;print('vllm',vllm.__version__,'python',sys.version)"; df -h .; } >> $R/environment.txt 2>&1

# ---------------------------------------------------------------- S1: 7B AgentInstruct calibration
if ! done_ ai7b_calib; then
  start_server "$M7" 8192 ai7b
  $PY gpu_replay.py smoke --model "$M7" --out $R/ai7b || exit 1
  $PY gpu_replay.py calib --model "$M7" --out $R/ai7b || exit 1
  mark ai7b_calib
fi

# ---------------------------------------------------------------- S2: 3B AgentInstruct calibration
if ! done_ ai3b_calib; then
  start_server "$M3" 8192 ai3b
  $PY gpu_replay.py smoke --model "$M3" --out $R/ai3b || exit 1
  $PY gpu_replay.py calib --model "$M3" --out $R/ai3b || exit 1
  mark ai3b_calib
fi

# ---------------------------------------------------------------- S3: 7B SWE-Gym calibration, 32k
if ! done_ sw7b_calib; then
  start_server "$M7" 32768 sw7b
  $PY gpu_replay.py smoke --model "$M7" --max-len 32768 --out $R/sw7b || exit 1
  $PY gpu_replay.py calib --model "$M7" --max-len 32768 --out $R/sw7b \
      --workload workload_swegym.json --envs gpt-4o \
      --grid-ctx 64 512 2048 4096 8192 16384 24576 30000 || exit 1
  mark sw7b_calib
fi
if [ ! -f calib_pack.tar.gz ]; then
  tar czf calib_pack.tar.gz $R/ai7b/calib_* $R/ai3b/calib_* $R/sw7b/calib_* $R/environment.txt
  log "=== DOWNLOAD calib_pack.tar.gz NOW and send it; the run goes on meanwhile ==="
fi

# ---------------------------------------------------------------- S4: 7B sweep, capacity test, repeat
if ! done_ ai7b_sweep; then
  start_server "$M7" 8192 ai7b_sweep
  [ -f $R/ai7b_recal/calib_meta.json ] || $PY gpu_replay.py calib --model "$M7" --out $R/ai7b_recal || exit 1
  [ -f predictions_ai7b.json ] || log "=== waiting for predictions_ai7b.json (upload it to this folder) ==="
  $PY gpu_replay.py sweep --model "$M7" --out $R/ai7b --rep 0 --wait-for predictions_ai7b.json \
      --levels 0.3 0.6 0.8 0.9 --tasks 1500 --max-minutes 25 || exit 1
  $PY gpu_replay.py rates --model "$M7" --out $R/ai7b --rep 0 --wait-for predictions_ai7b.json \
      --tasks 1500 --max-minutes 20 || exit 1
  $PY gpu_replay.py sweep --model "$M7" --out $R/ai7b --rep 1 \
      --levels 0.3 0.6 0.8 0.9 --tasks 1500 --max-minutes 25 || exit 1
  mark ai7b_sweep
fi

# ---------------------------------------------------------------- S5: 3B sweep
if ! done_ ai3b_sweep; then
  [ -f predictions_ai3b.json ] || log "=== waiting for predictions_ai3b.json (upload it to this folder) ==="
  start_server "$M3" 8192 ai3b_sweep
  $PY gpu_replay.py sweep --model "$M3" --out $R/ai3b --rep 0 --wait-for predictions_ai3b.json \
      --levels 0.3 0.6 0.8 0.9 --tasks 1500 --max-minutes 25 || exit 1
  mark ai3b_sweep
fi

# ---------------------------------------------------------------- S6: SWE-Gym sweep, 32k
if ! done_ sw7b_sweep; then
  [ -f predictions_sw7b.json ] || log "=== waiting for predictions_sw7b.json (upload it to this folder) ==="
  start_server "$M7" 32768 sw7b_sweep
  $PY gpu_replay.py sweep --model "$M7" --max-len 32768 --out $R/sw7b --rep 0 \
      --workload workload_swegym.json --envs gpt-4o --wait-for predictions_sw7b.json \
      --levels 0.5 0.8 0.9 --tasks 400 --max-minutes 40 || exit 1
  mark sw7b_sweep
fi

stop_server
cp run2.log $R/ 2>/dev/null
tar czf results2.tar.gz $R
log "DONE: download results2.tar.gz, then delete the container"
