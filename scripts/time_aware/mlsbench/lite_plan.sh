#!/bin/bash
# In an MLS-Bench Chalk sandbox, as the unprivileged user: run a sweep plan (lite_plan.py) with one
# memory watcher for all its containers. Restartable: rerun the same command.
#
#   setsid -f bash scripts/time_aware/mlsbench/lite_plan.sh scripts/time_aware/mlsbench/plans/<plan>.json \
#     > /tmp/mar_rl/mlsbench/logs/plan_<name>.out 2>&1 < /dev/null
set -euo pipefail
plan=$(realpath "$1"); shift
cd "$(dirname "$0")/../../.."
source scripts/time_aware/mlsbench/mlsbench_env.sh
sd=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["state_dir"])' "$plan")
mkdir -p "$sd"
"$VIRTUAL_ENV/bin/python" scripts/time_aware/rollout_mem_watch.py --cap-gb "${MLSBENCH_MEM_CAP_GB:-64}" \
  --min-free 0.10 --log "$sd/mem_watch.log" > /dev/null 2>&1 &
watch=$!; echo "$watch" > "$sd/MEMWATCH_PID"
trap 'kill $watch 2>/dev/null || true' EXIT
PYTHONPATH=environments/time_aware${PYTHONPATH:+:$PYTHONPATH} "$VIRTUAL_ENV/bin/python" \
  scripts/time_aware/mlsbench/lite_plan.py "$plan" "$@"
