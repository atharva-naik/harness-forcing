#!/bin/bash
# Training-only install of upstream prime-rl (Nov 25, 2026): the pinned rollout install (setup_prime_rl.sh, 9b1904e7d
# of Oct 13) cannot train Qwen3.5 with context parallelism (Ulysses CP crashes in backward), which long segments need.
# Rollouts and evaluation keep using the pinned install with our verifiers patches; this one only runs
# scripts/time_aware/distill/run_sft.sh. Idempotent.
#
#   source infra/time_aware/site.env.<site>; bash infra/time_aware/setup_prime_rl_sft.sh [dir]   (default /tmp/mar_rl/prime-rl-sft)
set -euo pipefail
P=${1:-${MAR_SCRATCH:-/tmp/mar_rl}/prime-rl-sft}
COMMIT=5bf34e439          # upstream main on 2026-11-24; tested: Qwen3.5-27B LoRA, CP 2, 16k tokens, 3 steps (Nov 25)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d "$P/.git" ] || git clone -q https://github.com/PrimeIntellect-ai/prime-rl.git "$P"
cd "$P"
git -c safe.directory='*' fetch -q origin 2>/dev/null || true
git -c safe.directory='*' checkout -q "$COMMIT"
git -c safe.directory='*' -c url."https://github.com/".insteadOf="git@github.com:" submodule update -q --init --recursive
unset VIRTUAL_ENV
uv sync -q --inexact --extra gpu --extra flash-attn --extra kernels --no-install-package mooncake-transfer-engine
.venv/bin/python -c "import prime_rl, torch, flash_attn; print('prime-rl-sft ok:', torch.__version__, 'flash-attn', flash_attn.__version__)"
