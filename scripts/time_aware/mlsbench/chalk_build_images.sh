#!/bin/bash
# In a Chalk sandbox, as root: build MLS-Bench Harbor base images as Apptainer directory images
# (gVisor has no FUSE, so SIFs cannot be mounted; domains/mlsbench.py prefers a directory image
# when one exists). The bundles' Dockerfiles say `FROM bohanlyu2022/mlsbench-harbor-<pkg>:latest`
# without a digest, so each build records the digest it pulled in <image>/.digest.
#
#   setsid -f bash scripts/time_aware/mlsbench/chalk_build_images.sh deap scikit-learn ...
set -uo pipefail
images=${TIME_AWARE_MLSBENCH_IMAGES:-/tmp/mar_rl/mlsbench/images}
logs=$(dirname "$images")/logs
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-/tmp/mar_rl/apptainer_cache} APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/tmp/mar_rl/apptainer_tmp}
mkdir -p "$images" "$logs" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
for pkg in "$@"; do
  d=$images/mlsbench-harbor-$pkg
  [ -f "$d/.complete" ] && continue
  rm -rf "$d"
  echo "$(date -u +%T) build $pkg"
  if apptainer build --sandbox "$d" "docker://bohanlyu2022/mlsbench-harbor-$pkg:latest" > "$logs/build_$pkg.log" 2>&1; then
    grep -oE 'sha256:[0-9a-f]{64}' "$logs/build_$pkg.log" | head -1 > "$d/.digest"
    # Harbor's agent and verifier run as root; ours run unprivileged, so make every file readable
    # (cv-dbm-sampler's image had a root-only checkpoint, and the workspace copy failed; Nov 4)
    chmod -R a+rX "$d"
    touch "$d/.complete"; echo "$(date -u +%T) done $pkg $(du -sh "$d" | cut -f1)"
    # Drop the layer cache after every image, not only at the end: /tmp is RAM on Chalk, and the
    # cache of a dozen images (~150 GB) on top of the images themselves took a 768 GiB sandbox down
    # twice during builds (mlsb-p, Nov 10)
    apptainer cache clean -f >/dev/null 2>&1
  else
    echo "$(date -u +%T) FAILED $pkg ($logs/build_$pkg.log)"
  fi
done
apptainer cache clean -f >/dev/null 2>&1   # /tmp is RAM on Chalk: drop the layer cache
echo "$(date -u +%T) all done"
