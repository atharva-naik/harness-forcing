#!/bin/bash
# In an MLS-Bench Chalk sandbox (chalk_provision.sh), as the unprivileged user: one arm of the
# MLS-Bench-Lite sweeps, i.e. every Lite task once with one model at one budget. Serves the model on
# GPUs 0..GRID_TP-1 (unless MLSBENCH_SERVER_URL is set), runs one memory watcher, and packs the tasks
# onto the other GPUs with lite_queue.py. Restartable: rerun the same command after a crash or a
# preemption and only unfinished tasks run again.
#
#   setsid -f bash scripts/time_aware/mlsbench/lite_sweep.sh <label> <out_dir> <budget_scale> > <out_dir>.log 2>&1
#
# Arms (the user, Nov 5): budget sweep with the untrained 4B (0.2 = 1 h, 2 = 10 h; 1 = 5 h is done) and
# model size at 5 h (9B, 27B):
#   bash .../lite_sweep.sh base-qwen35-4b-think-1h  $MAR_SCRATCH/mlsbench/runs/lite_4b_1h  0.2
#   bash .../lite_sweep.sh base-qwen35-4b-think-10h $MAR_SCRATCH/mlsbench/runs/lite_4b_10h 2
#   GRID_MODEL=Qwen/Qwen3.5-9B GRID_LORA=0 \
#     bash .../lite_sweep.sh base-qwen35-9b-think $MAR_SCRATCH/mlsbench/runs/lite_9b_5h 1
#   GRID_MODEL=Qwen/Qwen3.5-27B GRID_LORA=0 GRID_TP=2 \
#     bash .../lite_sweep.sh base-qwen35-27b-think $MAR_SCRATCH/mlsbench/runs/lite_27b_5h 1
#
# MLSBENCH_TASK_GPUS overrides the task GPUs (default: every GPU not serving the model);
# LITE_QUEUE_ARGS passes more lite_queue.py flags (e.g. "--tasks a,b" or "--dry-run").
set -euo pipefail
label=$1; out=$2; scale=$3
cd "$(dirname "$0")/../../.."
export MLSBENCH_BUDGET_SCALE=$scale
source scripts/time_aware/mlsbench/mlsbench_env.sh
mkdir -p "$out"
echo "$(date -u +%FT%TZ) sweep arm $label: model ${GRID_MODEL:-Qwen/Qwen3.5-4B}, TP ${GRID_TP:-1}, budget scale $scale" \
  "(rollout timeout ${MLSBENCH_ROLLOUT_TIMEOUT} s)" >> "$out/phases.log"
tp=${GRID_TP:-1}
n=$(nvidia-smi -L | grep -c '^GPU')
server=""
if [ -z "${MLSBENCH_SERVER_URL:-}" ]; then
  port=${SERVE_PORT:-8000}
  export MLSBENCH_SERVER_URL=http://localhost:$port
  SERVE_PORT=$port setsid bash scripts/time_aware/mlsbench/chalk_serve.sh "$out" &
  server=$!
  task_gpus=${MLSBENCH_TASK_GPUS:-$(seq -s, "$tp" $((n - 1)))}
else
  task_gpus=${MLSBENCH_TASK_GPUS:-$(seq -s, 0 $((n - 1)))}
fi
"$VIRTUAL_ENV/bin/python" scripts/time_aware/rollout_mem_watch.py --cap-gb "${MLSBENCH_MEM_CAP_GB:-64}" \
  --min-free 0.10 --log "$out/mem_watch.log" > /dev/null 2>&1 &
watch=$!; echo "$watch" > "$out/MEMWATCH_PID"
trap 'kill $watch 2>/dev/null || true; [ -n "$server" ] && kill -- -"$server" 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do curl -sf "$MLSBENCH_SERVER_URL/v1/models" >/dev/null && break; sleep 10; done
curl -sf "$MLSBENCH_SERVER_URL/v1/models" >/dev/null || { echo "no model server at $MLSBENCH_SERVER_URL; see $out/inference.log"; exit 1; }
PYTHONPATH=environments/time_aware${PYTHONPATH:+:$PYTHONPATH} "$VIRTUAL_ENV/bin/python" \
  scripts/time_aware/mlsbench/lite_queue.py --label "$label" --out "$out" --server-url "$MLSBENCH_SERVER_URL" \
  --gpus "$task_gpus" ${LITE_QUEUE_ARGS:-}
echo "$(date -u +%FT%TZ) sweep arm $label done" >> "$out/phases.log"
