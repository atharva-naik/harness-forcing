#!/bin/bash
# In an MLS-Bench Chalk sandbox, as the unprivileged user: start each task's oracle (its strongest
# baseline) through the official verifier, let it run for <seconds>, then save the first minutes of
# its eval logs (and any errors) to logs/probe_<task>.txt and stop it. Tells "trains normally" from
# "fails at setup" without waiting hours for a full verifier run. One task at a time.
#
#   bash scripts/time_aware/mlsbench/probe_logs.sh <seconds> <task>=<gpu ids> ...
set -uo pipefail
secs=$1; shift
cd "$(dirname "$0")/../../.."
export MLSBENCH_BASH_MAX_MEMORY_BYTES=$((1 << 46))
source scripts/time_aware/mlsbench/mlsbench_env.sh
export TIME_AWARE_MLSBENCH_WORK=$MAR_SCRATCH/mlsbench/probe_jobs
logs=$MAR_SCRATCH/mlsbench/logs
for slot in "$@"; do
  task=${slot%%=*}; rm -rf "$TIME_AWARE_MLSBENCH_WORK"; mkdir -p "$TIME_AWARE_MLSBENCH_WORK"
  # the verifier is cut off after $secs by the adapter itself, which stops its whole session
  PROBE_TIMEOUT=$secs "$VIRTUAL_ENV/bin/python" scripts/time_aware/mlsbench/oracle_probe.py "$slot" > "$logs/probe_$task.out" 2>&1
  out=$logs/probe_$task.txt
  { echo "### $task ($(date -u +%T))"
    grep -v "cannot remove" "$logs/probe_$task.out" | tail -3
    for d in "$TIME_AWARE_MLSBENCH_WORK"/score-*; do
      ls "$d/logs/verifier" 2>/dev/null | tr '\n' ' '; echo
      for f in "$d"/logs/verifier/*seed*.log; do
        echo "--- $(basename "$f")"; grep -iE "error|Traceback|denied|Read-only|No such|cuda|device|TRAIN_METRICS|TEST_METRICS" "$f" | head -4 | cut -c1-220; tail -"${TAIL:-2}" "$f" | cut -c1-220
      done
      cat "$d/logs/verifier/eval_failures.txt" "$d/logs/verifier/score_error.txt" 2>/dev/null | head -6
    done; } > "$out" 2>&1
done
