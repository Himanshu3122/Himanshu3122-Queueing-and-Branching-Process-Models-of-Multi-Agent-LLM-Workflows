#!/usr/bin/env bash
# Whole GPU run: start vLLM, wait for it, smoke test, calibration, load sweep, pack results.
# Usage on the GPU machine, in the folder holding gpu_replay.py and workload.json:
#   nohup bash run_gpu.sh > run.log 2>&1 &
#   tail -f run.log          # watch; Ctrl+C stops watching, not the run
# About 2.5-3 hours on one RTX 4090 / L40S. Stops by itself; then download results.tar.gz.
set -u
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
mkdir -p results

{ nvidia-smi; python -c "import vllm,sys;print('vllm',vllm.__version__,'python',sys.version)"; } > results/environment.txt 2>&1

echo "[$(date)] starting vLLM server"
nohup vllm serve "$MODEL" --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching ${VLLM_EXTRA:-} > results/vllm_server.log 2>&1 &
echo "vllm serve $MODEL --max-model-len 8192 --gpu-memory-utilization 0.90 --no-enable-prefix-caching ${VLLM_EXTRA:-}" >> results/environment.txt

for i in $(seq 1 120); do            # up to 20 min for the model download and load
  curl -s http://127.0.0.1:8000/v1/models > /dev/null && break
  sleep 10
done
curl -s http://127.0.0.1:8000/v1/models > /dev/null || { echo "server did not start; see results/vllm_server.log"; exit 1; }
echo "[$(date)] server up"

python gpu_replay.py smoke --model "$MODEL" || exit 1

echo "[$(date)] calibration"
python gpu_replay.py calib --model "$MODEL" || exit 1

echo "[$(date)] load sweep"
python gpu_replay.py sweep --model "$MODEL" --levels 0.3 0.6 0.8 0.9 --tasks 1500 --max-minutes 25 || exit 1

echo "[$(date)] packing results"
cp run.log results/ 2>/dev/null
tar czf results.tar.gz results
echo "[$(date)] DONE: download results.tar.gz, then stop and delete the instance"
