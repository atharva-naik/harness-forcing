#!/bin/bash
# In the MLS-Bench Chalk sandbox, as the unprivileged user: one GPU phase of the MLS-Bench-Lite
# evaluation. The model is served once on GPU 0; each task then runs as its own eval (1 rollout),
# all at once, pinned to its own GPUs: its rollout container, its jobs and its final scoring see
# only those (APPTAINERENV_CUDA_VISIBLE_DEVICES), as each Harbor task gets its own GPUs.
#
#   bash scripts/time_aware/mlsbench/chalk_eval_gpu.sh <label> <adapter_dir|base> <out_dir> <task>=<gpu ids> ...
#     e.g. ... robomimic-bc-loss=1 robo-humanoid-sim2real-algo=2 llm-qat-algorithm=3
#
# MLSBENCH_SERVER_URL (optional): the model is served elsewhere (e.g. on an A100 in its own sandbox,
# `chalk sandbox create --port 8000` gives its https Web URL), so every GPU here can run tasks.
#
# Memory: each container's resident memory is capped at MLSBENCH_MEM_CAP_GB (default 64, what the
# 1-GPU tasks declare) by rollout_mem_watch.py, which kills the largest process of a container
# over the cap (no cgroups on Chalk); the per-command address-space cap is lifted for CUDA.
# MLSBENCH_NO_MEMWATCH=1: the caller runs the one watcher (lite_queue.py launches a phase per task).
#
# GRID_MODEL / GRID_TP / GRID_LORA (grid_eval.sh) pick the model; a local server then takes GPUs
# 0..GRID_TP-1, so task slots must not use them.
set -euo pipefail
label=$1; adapter=$2; out=$3; shift 3
cd "$(dirname "$0")/../../.."
export MLSBENCH_BASH_MAX_MEMORY_BYTES=$((1 << 46))
source scripts/time_aware/mlsbench/mlsbench_env.sh
export GRID_PORT=${GRID_PORT:-8200} GRID_SERVER_RUNNING=1
backend=${GRID_BACKEND_PORT:-8300}
mkdir -p "$out"
echo "$(date -u +%FT%TZ) GPU phase: $*" >> "$out/phases.log"

server=""
if [ -n "${MLSBENCH_SERVER_URL:-}" ]; then
  export GRID_BASE_URL=${MLSBENCH_SERVER_URL%/}/v1
else
  export GRID_BASE_URL=http://localhost:$GRID_PORT/v1
  SERVE_GPUS=$(seq -s, 0 $((${GRID_TP:-1} - 1))) SERVE_PORT=$GRID_PORT SERVE_BACKEND_PORT=$backend \
    nohup bash scripts/time_aware/mlsbench/chalk_serve.sh "$out" > /dev/null 2>&1 &
  server=$!; echo "$server" > "$out/INFERENCE_PID"
fi
watch=""
if [ "${MLSBENCH_NO_MEMWATCH:-0}" != 1 ]; then
  "$VIRTUAL_ENV/bin/python" scripts/time_aware/rollout_mem_watch.py --cap-gb "${MLSBENCH_MEM_CAP_GB:-64}" \
    --min-free 0.10 --log "$out/mem_watch.log" > /dev/null 2>&1 &
  watch=$!; echo "$watch" > "$out/MEMWATCH_PID"
fi
trap 'kill $server $watch 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do curl -sf "$GRID_BASE_URL/models" >/dev/null && break; sleep 10; done
curl -sf "$GRID_BASE_URL/models" >/dev/null || { echo "no model server at $GRID_BASE_URL; see $out/inference.log"; exit 1; }

pids=()
for slot in "$@"; do
  task=${slot%%=*}; gpu_ids=${slot#*=}
  # writable copies of the image paths this task's package writes (domains/mlsbench.WRITABLE_DIRS),
  # bound into the rollout container and inherited by the eval's jobs and scoring
  binds=$("$VIRTUAL_ENV/bin/python" -c "import sys; from pathlib import Path; from time_aware.domains import mlsbench as mb; print(','.join(mb.writable_binds(mb.load_problem(sys.argv[1]), Path(sys.argv[2]))))" "$task" "$out/$task/writable")
  ( export APPTAINERENV_CUDA_VISIBLE_DEVICES=$gpu_ids MLSBENCH_TASKS=$task MLSBENCH_MAX_GPUS=8 \
      MLSBENCH_GROUP_SIZE=1 MLSBENCH_INFLIGHT=1
    export APPTAINER_BIND=$MLSBENCH_UV_BIND${binds:+,$binds}
    exec scripts/time_aware/grid_eval.sh "$label" "$adapter" "$out/$task" 0 ) > "$out/$task.out" 2>&1 &
  pids+=($!); echo "$task on GPU $gpu_ids: pid ${pids[-1]}" | tee -a "$out/phases.log"
done
wait "${pids[@]}" || true
echo "$(date -u +%FT%TZ) GPU phase done" >> "$out/phases.log"
