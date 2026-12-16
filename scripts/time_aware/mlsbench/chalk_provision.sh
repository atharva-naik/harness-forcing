#!/bin/bash
# Laptop side: create a Chalk sandbox for MLS-Bench evals, install everything, fetch the pinned
# task bundles, build the task images, restore earlier outputs from the volume, and start the
# backup loop. Also used to replace a sandbox that was lost (pre-emption, crash, expiry).
#
#   scripts/time_aware/mlsbench/chalk_provision.sh <name> "<image packages>" [gpus]
#     e.g. chalk_provision.sh mlsbench-lite "deap scikit-learn causal-bnlearn" 4
#     "-" builds no task images (e.g. a sandbox that only serves the model: PORT=8000, gpus 1)
#
# Env: SKIP_RESTORE (1: do not copy earlier outputs back from the volume), SETUP_POLLS (30-s checks to wait for setup, default 240), MODELS (Hugging Face models to download, default Qwen/Qwen3.5-4B), TASK_IMAGES (tasks whose
# Dockerfiles have build steps, chalk_build_task_images.sh), CPU (default 64), MEMORY (default 512Gi), LIFETIME (default 120h), PORT (expose this port as
# an https Web URL, e.g. for a model server other sandboxes use), BUNDLE (git bundle of
# origin/time-aware; default the v3 one in the main checkout's outputs/). Local changes on top
# of the bundle are copied in with chalk_sync.sh from this checkout. Log:
# outputs/chalk_runs/provision_<name>.log in the main checkout.
set -uo pipefail
name=${1:?sandbox name}; pkgs=${2:?image packages}; gpus=${3:-4}
cd "$(git rev-parse --show-toplevel)"
main=$(git worktree list --porcelain | awk '/^worktree /{print $2; exit}')   # the main checkout
bundle=${BUNDLE:-$main/outputs/chalk_runs/bundle/lhsu_time_aware.bundle}
log=$main/outputs/chalk_runs/provision_$name.log; mkdir -p "$(dirname "$log")"
MLSBENCH_COMMIT=b873944969c53b01e4ee6e843c77767b8c702485   # docs/time_aware/MLSBENCH.md
q() { grep -vE 'Fetching sandbox|Sandbox info fetched|Session ID|host name'; }
# Run a command with a time limit: SIGTERM, then SIGKILL 5 s later. (macOS has no `timeout`, and a
# perl `alarm` before `exec` does not work for chalk: Go programs catch and ignore SIGALRM, Nov 4.)
tmo() { local s=$1; shift; perl -e 'my $t = shift; my $pid = fork(); if (!$pid) { exec @ARGV or exit 127 } local $SIG{ALRM} = sub { kill "TERM", $pid; sleep 5; kill "KILL", $pid }; alarm $t; waitpid($pid, 0); alarm 0; exit($? >> 8 || ($? & 127 ? 124 : 0))' "$s" "$@"; }
x() { tmo "${T:-600}" chalk sandbox exec -n "$name" -- bash -c "$1" </dev/null 2>&1 | q; }
say() { echo "$(date -u +%T) $*" | tee -a "$log"; }

say "create $name ($gpus x H100, ${CPU:-64} CPU, ${MEMORY:-512Gi})"
tmo 900 chalk sandbox create -i nvidia/cuda:12.8.1-devel-ubuntu22.04 -n "$name" --gpu "nvidia-h100-80gb:$gpus" \
  --cpu "${CPU:-64}" --memory "${MEMORY:-512Gi}" --lifetime "${LIFETIME:-120h}" \
  --volume chalk://${VOLUME:-lhsu-v3-backups}=/mnt/backup --with-local-file "$bundle:/opt/bundle/lhsu.bundle" \
  ${PORT:+--port "$PORT"} --tags "project=time-aware,purpose=mlsbench" </dev/null 2>&1 | sed 's/\x1b\[[0-9;]*m//g' \
  | grep -E '^ (Id|Status|Web URL) |Unschedul|rror|invalid|capacity|quota' | tee -a "$log"
# A GPU sandbox can sit in pending for a few minutes before it runs (Nov 4).
up=""
for _ in $(seq 1 30); do
  tmo 120 chalk sandbox get -n "$name" </dev/null 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -q running && { up=1; break; }
  sleep 30
done
[ -n "$up" ] || { say "not running after 15 min; stop"; exit 1; }

say "seed repo"
x 'apt-get update -qq && apt-get install -y -qq git >/dev/null 2>&1 && git init -q /tmp/mar/LongHorizonSpeedUp &&
   cd /tmp/mar/LongHorizonSpeedUp && git fetch -q /opt/bundle/lhsu.bundle refs/remotes/origin/time-aware:refs/heads/time-aware &&
   git checkout -q time-aware && git log --oneline -1' >> "$log"
scripts/time_aware/chalk_sync.sh "$name" 2>&1 | grep -E 'base|synced' | tee -a "$log"

say "install, model download, MLS-Bench bundles (background in the sandbox)"
x "cd /tmp/mar/LongHorizonSpeedUp && nohup bash -c '
  bash infra/time_aware/setup_chalk.sh > /tmp/setup.log 2>&1
  set +u; source infra/time_aware/site.env.chalk
  mkdir -p /tmp/mar_rl/mlsbench && cd /tmp/mar_rl/mlsbench && rm -rf MLS-Bench &&
  git clone -q --filter=blob:none --no-checkout https://github.com/Imbernoulli/MLS-Bench.git && cd MLS-Bench &&
  git checkout -q $MLSBENCH_COMMIT -- harbor/run-modal-lite.yaml &&
  git config core.sparseCheckout true && git config core.sparseCheckoutCone false &&
  { grep -oE \"mls-bench__[A-Za-z0-9_-]+\" harbor/run-modal-lite.yaml | sort -u | sed \"s|^|/harbor/tasks-docker/|; s|\$|/|\"; echo /harbor/run-modal-lite.yaml; } > .git/info/sparse-checkout &&
  git checkout -q $MLSBENCH_COMMIT && git read-tree -mu HEAD && echo \"### bundles \$(ls harbor/tasks-docker | wc -l)\" >> /tmp/setup.log
  mkdir -p /tmp/mar_rl/mlsbench/jobs /tmp/mar_rl/mlsbench/runs /tmp/mar_rl/mlsbench/logs &&
  chown mar:mar /tmp/mar_rl/mlsbench /tmp/mar_rl/mlsbench/jobs /tmp/mar_rl/mlsbench/runs /tmp/mar_rl/mlsbench/logs  # evals can start while images build
  cd /tmp/mar/LongHorizonSpeedUp && { [ \"$pkgs\" = - ] || bash scripts/time_aware/mlsbench/chalk_build_images.sh $pkgs >> /tmp/setup.log 2>&1; }
  # task images build under /srv (root disk): skip them on hosts whose root disk is small (25 GB on some 512-GiB hosts, Dec 6)
  [ -z \"${TASK_IMAGES:-}\" ] || [ \$(df -k --output=avail / | tail -1) -lt 70000000 ] || bash scripts/time_aware/mlsbench/chalk_build_task_images.sh ${TASK_IMAGES:-} >> /tmp/setup.log 2>&1
  # weights after the images (memory peaks during the builds), on /srv: /tmp is capped (473 GB on a
  # 768 GiB sandbox) and holds the images. HF_HOME already holds a few small files by now.
  # (only if /srv has room: on some 512-GiB sandboxes the root disk is 25 GB, and the download filled it, Nov 25)
  [ -L \$HF_HOME ] || [ \$(df -k --output=avail /srv | tail -1) -lt 200000000 ] || { mkdir -p /srv/hf_cache && chmod 755 /srv && cp -a \$HF_HOME/. /srv/hf_cache/ && rm -r \$HF_HOME && ln -s /srv/hf_cache \$HF_HOME; }
  for m in ${MODELS:-Qwen/Qwen3.5-4B}; do \$VIRTUAL_ENV/bin/python -c \"import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1])\" \$m >> /tmp/setup.log 2>&1 && echo \"### model \$m\" >> /tmp/setup.log; done
  chown -R mar:mar /tmp/mar_rl /srv/hf_cache 2>/dev/null; echo \"### READY\" >> /tmp/setup.log' >/dev/null 2>&1 &" >/dev/null
for _ in $(seq 1 "${SETUP_POLLS:-240}"); do   # 30 s each: 2 h by default (image builds dominate: nanogpt alone took 27 min)
  sleep 30
  T=60 x 'grep -q READY /tmp/setup.log && echo ready' | grep -q ready && break
done
x 'grep -E "^###|passed|failed|FAILED|done " /tmp/setup.log | tail -12' | tee -a "$log"
x 'grep -q "SETUP DONE" /tmp/setup.log && grep -q READY /tmp/setup.log && echo ok' | grep -q ok \
  || { say "setup did not finish; stop"; exit 1; }

say "restore earlier outputs from the volume (unless SKIP_RESTORE=1); start the backup loop"
[ "${SKIP_RESTORE:-0}" = 1 ] && restore=: || restore="rsync -a /mnt/backup/mlsbench/runs/ /tmp/mar_rl/mlsbench/runs/"
T=3600 x 'mkdir -p /tmp/mar_rl/mlsbench/runs && '"$restore"' 2>/dev/null;
  chown -R mar:mar /tmp/mar_rl/mlsbench; cd /tmp/mar/LongHorizonSpeedUp &&
  setsid -f bash scripts/time_aware/mlsbench/chalk_backup_loop.sh "${BACKUP_EVERY:-600}" > /tmp/mar_rl/mlsbench/logs/backup_loop.log 2>&1 < /dev/null;
  sleep 2; echo "backup loop pid $(cat /tmp/mar_rl/mlsbench/BACKUP_PID)"; ls /tmp/mar_rl/mlsbench/runs | wc -l' | tee -a "$log"
say "done"
