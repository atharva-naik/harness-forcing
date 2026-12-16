#!/bin/bash
# Prepare a sandbox for data-A collection (blog experiment 3): add the part's non-Lite MLS-Bench bundles to the
# sparse checkout, build the base images they need, and check that every task loads.
#
#   bash scripts/time_aware/mlsbench/prep_dataA.sh <1|2>      (as root, from the repo root, on a provisioned sandbox)
#
# Part 1 and 2 are the task lists of plans/dataA_part1.json and dataA_part2.json. Adding bundles only adds folders
# under harbor/tasks-docker/ (same pinned commit); running plans are not affected. Images already built (a .complete
# marker) are skipped. Logs: /tmp/mar_rl/mlsbench/logs/prep_dataA_<part>.log. No deletions.
set -uo pipefail
part=${1:?part 1 or 2, or a plan file}
plan=scripts/time_aware/mlsbench/plans/dataA_part$part.json; [ -f "$part" ] && { plan=$part; part=$(basename $part .json); }
L=/tmp/mar_rl/mlsbench/logs/prep_dataA_$part.log; mkdir -p "$(dirname $L)"
PY=/tmp/mar_rl/prime-rl/.venv/bin/python
MB=/tmp/mar_rl/mlsbench/MLS-Bench
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
tasks=$($PY -c "import json; print(' '.join(json.load(open('$plan'))['tasks']))")
say "part $part: $(echo $tasks | wc -w) tasks"

# 1. bundles
for t in $tasks; do
  grep -qx "/harbor/tasks-docker/mls-bench__$t/" $MB/.git/info/sparse-checkout || echo "/harbor/tasks-docker/mls-bench__$t/" >> $MB/.git/info/sparse-checkout
done
( cd $MB && git -c safe.directory='*' read-tree -mu HEAD ) >> $L 2>&1 || { say "sparse checkout FAILED"; exit 1; }
chown -R mar:mar $MB/harbor/tasks-docker
for t in $tasks; do [ -f $MB/harbor/tasks-docker/mls-bench__$t/task.toml ] || { say "BUNDLE MISSING $t"; exit 1; }; done
say "bundles ok"

# 2. base images (package names from each Dockerfile's FROM line)
pkgs=$(for t in $tasks; do grep -oE 'mlsbench-harbor-[A-Za-z0-9_.-]+' $MB/harbor/tasks-docker/mls-bench__$t/environment/Dockerfile | head -1 | sed 's/mlsbench-harbor-//; s/:.*//'; done | sort -u)
need=""; for p in $pkgs; do [ -f /tmp/mar_rl/mlsbench/images/mlsbench-harbor-$p/.complete ] || need="$need $p"; done
say "packages: $(echo $pkgs | tr '\n' ' '); to build:${need:- none}"
if [ -n "$need" ]; then
  bash scripts/time_aware/mlsbench/chalk_build_images.sh $need >> $L 2>&1
fi
for p in $pkgs; do [ -f /tmp/mar_rl/mlsbench/images/mlsbench-harbor-$p/.complete ] || { say "IMAGE MISSING $p (see $L)"; exit 1; }; done
say "images ok"

# 3. every task loads and is supported
( cd environments/time_aware && TIME_AWARE_MLSBENCH_DIR=$MB/harbor/tasks-docker TIME_AWARE_MLSBENCH_IMAGES=/tmp/mar_rl/mlsbench/images \
  $PY - $tasks <<'EOF'
import sys
from time_aware.domains import mlsbench as mb
bad = 0
for t in sys.argv[1:]:
    assert t not in mb.LITE, f"{t} is a Lite task"
    p = mb.load_problem(t)
    print(f"{t}: gpus {p['gpus']}, memory {p.get('memory_mb')} MB, unsupported: {p['unsupported']}")
    bad += p["unsupported"] is not None
sys.exit(1 if bad else 0)
EOF
) >> $L 2>&1 && say "load check ok: part $part ready for plans/dataA_part$part.json" || { say "LOAD CHECK FAILED (see $L)"; exit 1; }
