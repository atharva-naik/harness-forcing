#!/bin/bash
# In a Chalk sandbox, as root: build task-specific images for MLS-Bench bundles whose Dockerfiles
# have build steps (data downloads, withheld test rows; see dockerfile_to_def.py). Each Dockerfile
# is replayed step by step as an Apptainer directory image at images/mlsbench-task-<task>; the
# adapter uses it when present. A failing step, including the bundles' own checks that the
# withheld data is gone, fails that task's build.
#
#   setsid -f bash scripts/time_aware/mlsbench/chalk_build_task_images.sh <task> ...
set -uo pipefail
cd "$(dirname "$0")/../../.."
images=${TIME_AWARE_MLSBENCH_IMAGES:-/tmp/mar_rl/mlsbench/images}
bundles=${TIME_AWARE_MLSBENCH_DIR:-/tmp/mar_rl/mlsbench/MLS-Bench/harbor/tasks-docker}
logs=$(dirname "$images")/logs
py=${PYTHON:-/tmp/mar_rl/prime-rl/.venv/bin/python}   # the CUDA base image has no system python
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-/tmp/mar_rl/apptainer_cache} APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/tmp/mar_rl/apptainer_tmp}
mkdir -p "$images" "$logs" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
# Build outside /tmp. Apptainer shows the host /tmp inside the build container (mount tmp = no does not
# change that for builds), and on Chalk /tmp holds our whole scratch, including the image being
# built: ai4sci-pla-binding-affinity's label-withholding step walks / and rewrote the image through
# its host path (Nov 4). Built under /srv (RAM-backed too), then moved into place.
build_root=${BUILD_ROOT:-/srv/mlsb-build}
# BUILD_ROOT (Nov 29): hosts with a 25-GB root disk cannot hold a large image under /srv. A build under /tmp is safe only
# for tasks whose RUN steps never write outside the image (checked per task: no step that walks / and rewrites files).
export APPTAINER_TMPDIR=$build_root/tmp APPTAINER_CACHEDIR=$build_root/cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
for task in "$@"; do
  d=$images/mlsbench-task-$task; b=$bundles/mls-bench__$task
  [ -f "$d/.complete" ] && continue
  rm -rf "$d"
  def=$logs/task_$task.def
  "$py" scripts/time_aware/mlsbench/dockerfile_to_def.py "$b" > "$def" || { echo "$(date -u +%T) FAILED $task (convert)"; continue; }
  echo "$(date -u +%T) build $task"
  tmpd=$build_root/mlsbench-task-$task; rm -rf "$tmpd"
  if apptainer build --sandbox "$tmpd" "$def" > "$logs/build_task_$task.log" 2>&1 && mv "$tmpd" "$d"; then
    chmod -R a+rX "$d"   # readable by the unprivileged eval user, as root reads everything under Harbor
    touch "$d/.complete"; echo "$(date -u +%T) done $task $(du -sh "$d" | cut -f1)"
    # drop the layer cache after every image: it lives under /srv, on the root overlay, which ran out of
    # space at ~74 GB on one host and took the sandbox down (mlsb-p, Nov 10)
    apptainer cache clean -f >/dev/null 2>&1
  else
    echo "$(date -u +%T) FAILED $task ($logs/build_task_$task.log)"
  fi
done
apptainer cache clean -f >/dev/null 2>&1   # /tmp is RAM on Chalk
echo "$(date -u +%T) all done"
