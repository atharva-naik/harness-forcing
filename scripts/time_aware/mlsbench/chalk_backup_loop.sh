#!/bin/bash
# In the MLS-Bench Chalk sandbox, as root: copy the eval outputs to the Chalk volume every
# INTERVAL seconds and commit them (`sync`: volume writes are staged until a commit).
#
#   setsid -f bash scripts/time_aware/mlsbench/chalk_backup_loop.sh [interval_s]
interval=${1:-1800}
src=${MAR_SCRATCH:-/tmp/mar_rl}/mlsbench/runs/
dst=/mnt/backup/mlsbench/runs/
echo $$ > "${MAR_SCRATCH:-/tmp/mar_rl}/mlsbench/BACKUP_PID"
scratch=${MAR_SCRATCH:-/tmp/mar_rl}
while :; do
  # eval outputs (traces, logs); the rollouts' workspace snapshots (written outside runs/, under
  # TIME_AWARE_SNAPSHOT_DIR); and the kept final-scoring dirs' verifier logs, without their
  # workspace copies (MLSBENCH_KEEP_SCORING; they were lost with a terminated sandbox on Nov 4)
  mkdir -p "$dst" /mnt/backup/mlsbench/snapshots /mnt/backup/mlsbench/scoring &&
    rsync -a --exclude 'jobs/' "$src" "$dst" &&
    rsync -a "$scratch/snapshots/" /mnt/backup/mlsbench/snapshots/ 2>/dev/null; \
    rsync -a --include 'score-*/' --include 'score-*/logs/***' --exclude '*' \
      "$scratch/mlsbench/jobs/" /mnt/backup/mlsbench/scoring/ 2>/dev/null; \
    sync /mnt/backup && echo "$(date -u +%FT%TZ) backed up and committed" || echo "$(date -u +%FT%TZ) backup failed"
  sleep "$interval"
done
