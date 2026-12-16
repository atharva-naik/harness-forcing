#!/bin/bash
# System prerequisites for a Chalk host sandbox (gVisor kernel, runs as root). Run once per
# sandbox, before `source infra/time_aware/site.env.chalk` and setup_prime_rl.sh.
#
# Two things differ from babel, both found by probing on 2026-10-16:
#   - apptainer must run with overlay disabled (underlay instead): gVisor cannot mount
#     overlayfs, and container creation fails with "mount overlay ... device or resource busy";
#   - .sif images cannot be mounted (no FUSE), so build_image.sh writes a directory image.
# Network-namespace isolation (`--net --network none`) also fails under gVisor, so rollout
# containers are not cut off from the network by apptainer here.
set -euo pipefail
APPTAINER_VERSION=1.3.6
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq git curl ca-certificates build-essential uidmap squashfs-tools procps rsync tini >/dev/null

if ! command -v apptainer >/dev/null; then
  # GitHub release downloads were reset mid-transfer once on Chalk; retry.
  curl -sSL --retry 6 --retry-all-errors --retry-delay 5 -o /tmp/apptainer.deb \
    "https://github.com/apptainer/apptainer/releases/download/v${APPTAINER_VERSION}/apptainer_${APPTAINER_VERSION}_amd64.deb"
  apt-get install -y -qq /tmp/apptainer.deb >/dev/null
fi
sed -i 's/^enable overlay = .*/enable overlay = no/; s/^enable underlay = .*/enable underlay = yes/' \
  /etc/apptainer/apptainer.conf
# A contained $HOME is a tmpfs of `sessiondir max size` MB (default 64). Images that do not move
# their caches to /tmp (MLS-Bench task images) filled it while the harness installed its uv
# script (Oct 31: "No space left on device"). It is RAM either way on Chalk (/tmp is RAM too).
sed -i 's/^sessiondir max size = .*/sessiondir max size = 4096/' /etc/apptainer/apptainer.conf
apptainer --version
grep -E '^enable (overlay|underlay)|^sessiondir max size' /etc/apptainer/apptainer.conf

# "localhost" must resolve to IPv4 loopback only. Chalk's H100 sandboxes (Oct 27) start with
# either an empty /etc/hosts, where "localhost" does not resolve (ZMQ binds fail with "No such
# device", the orchestrator cannot reach vLLM's router), or one listing "::1 localhost", where it
# resolves to IPv6 first. vLLM and its router listen on IPv4 only, and both runs whose sandboxes had
# the ::1 entry lost every model connection after 1.5-2.5 h, while the run without it kept going.
# So drop localhost from any ::1 line and make sure 127.0.0.1 maps it.
sed -i -E '/^::1[[:space:]]/ s/[[:space:]]localhost([[:space:]]|$)/\1/; /^::1[[:space:]]*$/d' /etc/hosts
grep -qE '^127\.0\.0\.1[[:space:]].*\blocalhost\b' /etc/hosts || echo "127.0.0.1 localhost" >> /etc/hosts
getent hosts localhost

# Chalk's /dev/shm is root-only (0755), so the unprivileged training user (see setup_chalk.sh)
# cannot create the POSIX semaphores behind Python's multiprocessing locks. Use the usual mode.
chmod 1777 /dev/shm
