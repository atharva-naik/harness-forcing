#!/bin/bash
# In the MLS-Bench Chalk sandbox, as the unprivileged user: one phase of the MLS-Bench-Lite
# evaluation (configs/eval_mlsbench_lite.toml) with the model served on GPU 0.
#
#   bash scripts/time_aware/mlsbench/chalk_eval.sh <label> <adapter_dir|base> <out_dir> <tasks> <max_gpus> <group_size>
#
# tasks: comma-separated MLS-Bench task names. Every rollout of the phase runs at once
# (inflight = tasks x group_size).
set -euo pipefail
label=$1; adapter=$2; out=$3; tasks=$4; max_gpus=$5; group=$6
cd "$(dirname "$0")/../../.."
source scripts/time_aware/mlsbench/mlsbench_env.sh
n=$(echo "$tasks" | tr ',' '\n' | grep -c .)
export MLSBENCH_TASKS=$tasks MLSBENCH_MAX_GPUS=$max_gpus MLSBENCH_GROUP_SIZE=$group
export MLSBENCH_INFLIGHT=$((n * group))
mkdir -p "$out"
echo "$(date -u +%FT%TZ) phase: $tasks (max_gpus $max_gpus, $group rollouts each, inflight $MLSBENCH_INFLIGHT)" >> "$out/phases.log"
exec scripts/time_aware/grid_eval.sh "$label" "$adapter" "$out" 0
