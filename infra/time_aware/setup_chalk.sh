#!/bin/bash
# Full install on a fresh Chalk host sandbox,: system prerequisites,
# prime-rl with our patches, the rollout image (a directory, see build_image.sh), then the
# environment tests. Run from the repo root as root; prints one "### <time> <step>" line per
# step so progress can be read from the log. Idempotent like setup_prime_rl.sh.
#
#   nohup bash infra/time_aware/setup_chalk.sh > /tmp/setup.log 2>&1 &
#
# Training then runs as the unprivileged user $CHALK_USER (default mar), because Apptainer
# instances started by root need a cgroup manager, and gVisor sandboxes have neither systemd
# nor a cgroup mount. Rootless instances skip cgroups unless limits are requested:
#
#   su mar -c 'cd /tmp/mar/LongHorizonSpeedUp && source infra/time_aware/site.env.chalk &&
#              scripts/time_aware/launch.sh rl <config> $MAR_SCRATCH/runs/<name>'
set -euo pipefail
cd "$(dirname "$0")/../.."
step() { echo "### $(date -u +%T) $*"; }
CHALK_USER=${CHALK_USER:-mar}

step "host prerequisites"
bash infra/time_aware/setup_chalk_host.sh

set +u; source infra/time_aware/site.env.chalk; set -u

step "prime-rl"
bash infra/time_aware/setup_prime_rl.sh

step "verifiers apptainer patch (directory images, optional --writable-tmpfs)"
if ! grep -q "VF_APPTAINER_WRITABLE_TMPFS" "$PRIME_RL/deps/verifiers/verifiers/v1/runtimes/apptainer.py"; then
  git -C "$PRIME_RL/deps/verifiers" apply "$MAR_REPO/infra/time_aware/verifiers_apptainer_gvisor.patch"
fi

step "rollout image"
bash infra/time_aware/build_image.sh > "$MAR_SCRATCH/image_build.log" 2>&1 \
  || { tail -30 "$MAR_SCRATCH/image_build.log"; exit 1; }
tail -6 "$MAR_SCRATCH/image_build.log"

step "pytest"
"$VIRTUAL_ENV/bin/python" -m pytest -q environments/time_aware/tests/ 2>&1 | tail -15

step "unprivileged user $CHALK_USER owns the repo and scratch"
id "$CHALK_USER" >/dev/null 2>&1 || useradd -m "$CHALK_USER"
chown -R "$CHALK_USER:$CHALK_USER" "$MAR_SCRATCH" "$(dirname "$MAR_REPO")"

step "SETUP DONE"
