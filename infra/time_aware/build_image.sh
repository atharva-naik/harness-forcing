#!/bin/bash
# Build the rollout container image (Python 3.12, SWI-Prolog, uv, and an offline wheel index
# for verifiers' bash harness). No sudo needed: `apptainer build --fakeroot`.
#
#   source infra/time_aware/site.env
#   bash infra/time_aware/build_image.sh            # v2 (with scoped libfaketime) -> $TIME_AWARE_IMAGE
#   bash infra/time_aware/build_image.sh plain      # v1 (no libfaketime), used by runs before Oct 16
#
# Rebuild if a verifiers update changes the bash harness's PEP 723 dependencies
# (verifiers.v1.harnesses.utils.launch.CHAT_PROGRAM_SOURCE): rollout containers have no DNS,
# so the harness must resolve them from the image's local index.
#
# If $TIME_AWARE_IMAGE does not end in .sif, the image is built as an unpacked directory
# (`--sandbox`). Chalk host sandboxes (gVisor, no FUSE) can only run directory images; see
# site.env.chalk. --fakeroot is skipped when already root, as on Chalk.
set -euo pipefail
: "${MAR_REPO:?source infra/time_aware/site.env first}"
def=$MAR_REPO/infra/time_aware/time_aware_v2_faketime.def
out=$TIME_AWARE_IMAGE
if [ "${1:-}" = "plain" ]; then
  def=$MAR_REPO/infra/time_aware/time_aware.def
  case "$TIME_AWARE_IMAGE" in
    *.sif) out=$(dirname "$TIME_AWARE_IMAGE")/time_aware.sif ;;
    *)     out=$(dirname "$TIME_AWARE_IMAGE")/time_aware_plain ;;   # directory image (Chalk)
  esac
fi
build_flags=(--force)
[ "$(id -u)" -eq 0 ] || build_flags+=(--fakeroot)
case "$out" in *.sif) ;; *) build_flags+=(--sandbox) ;; esac
mkdir -p "$(dirname "$out")"
apptainer build "${build_flags[@]}" "$out" "$def"
# Smoke test with the same containment flags verifiers' Apptainer runtime uses.
apptainer exec --cleanenv --containall --no-mount cwd,hostfs,bind-paths --no-eval "$out" \
  sh -c 'swipl --version && python3 --version && uv --version && ls /opt/simple | head -3'
echo "image: $out"
