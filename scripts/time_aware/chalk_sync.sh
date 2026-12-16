#!/bin/bash
# Copy the laptop checkout's code into a Chalk sandbox. Code is edited on the laptop only:
# the sandbox is disposable (it has a lifetime and can crash), so nothing should exist only
# there. Runs, venvs, images and caches stay in the sandbox's $MAR_SCRATCH.
#
#   scripts/time_aware/chalk_sync.sh <sandbox-name> [base-ref]
#
# Sends every file that differs from base-ref (default: the sandbox repo's HEAD, i.e. the
# commit it was seeded with from a git bundle), plus untracked non-ignored files, as a tar
# stream over `chalk sandbox exec` stdin. Deleted files are removed on the sandbox side too.
# Seed a new sandbox first, at create time:
#   git bundle create /tmp/lhsu.bundle origin/time-aware
#   chalk sandbox create ... --with-local-file /tmp/lhsu.bundle:/opt/bundle/lhsu.bundle
#   chalk sandbox exec -n <name> -- bash -c 'git init -q /tmp/mar/LongHorizonSpeedUp &&
#     cd /tmp/mar/LongHorizonSpeedUp && git fetch -q /opt/bundle/lhsu.bundle
#     refs/remotes/origin/time-aware:refs/heads/time-aware && git checkout -q time-aware'
# (a bundle of origin/<branch> stores a remote-tracking ref, so `git clone -b` cannot find it).
set -euo pipefail
name=${1:?usage: chalk_sync.sh <sandbox-name> [base-ref]}
remote_repo=${CHALK_MAR_REPO:-/tmp/mar/LongHorizonSpeedUp}
cd "$(git rev-parse --show-toplevel)"

# safe.directory: setup_chalk.sh hands the repo to an unprivileged user, and exec runs as root.
base=${2:-$(chalk sandbox exec -n "$name" -- git -c safe.directory='*' -C "$remote_repo" rev-parse HEAD </dev/null 2>/dev/null | tail -1)}
git cat-file -e "$base^{commit}" 2>/dev/null || { echo "base ref '$base' not found locally"; exit 1; }

changed=$( { git diff --name-only --diff-filter=d "$base"; git ls-files -o --exclude-standard; } | sort -u)
deleted=$(git diff --name-only --diff-filter=D "$base")
echo "base $base: $(echo "$changed" | grep -c . || true) changed/new, $(echo "$deleted" | grep -c . || true) deleted"
[ -n "$changed$deleted" ] || exit 0
echo "$changed" | sed 's/^/  + /'; [ -z "$deleted" ] || echo "$deleted" | sed 's/^/  - /'

# COPYFILE_DISABLE keeps macOS tar from adding ._* resource-fork files.
{ [ -z "$changed" ] || echo "$changed" | COPYFILE_DISABLE=1 tar -czf - -T -; } |
  chalk sandbox exec -n "$name" -- bash -c "
    set -e; cd '$remote_repo'
    # extract beside the repo, then mv each file into place: a new inode per file, so a bash script
    # that is running keeps reading its old copy (bash reads scripts incrementally; Nov 4)
    if [ -n '$changed' ]; then
      t=\$(mktemp -d '$remote_repo/.sync.XXXXXX'); tar -xzf - --no-same-owner -C \"\$t\"
      (cd \"\$t\" && find . -type f) | while read -r f; do mkdir -p \"\$(dirname \"\$f\")\"; mv -f \"\$t/\$f\" \"\$f\"; done
      rm -rf \"\$t\"
    fi
    chown -R --reference=. . 2>/dev/null || true   # keep the repo owner's ownership
    printf '%s\n' $(printf "'%s' " $deleted) | grep . | xargs -r rm -f
    echo synced into $remote_repo"
