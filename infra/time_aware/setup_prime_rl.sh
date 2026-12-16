#!/bin/bash
# The prime-rl install (vLLM server + verifiers) the Harness Forcing runs used, with the verifiers patches the forcing
# harness needs. Run on a GPU node after `source infra/time_aware/site.env`.
# Idempotent: re-running skips finished steps.
set -euo pipefail
: "${MAR_REPO:?source infra/time_aware/site.env first}"

PRIME_RL_COMMIT=9b1904e7d217bbfd125f3667582e87ea32b7563b   # main on 2026-10-13
ROUTER_WHEEL=https://github.com/PrimeIntellect-ai/router/releases/download/v0.2.2/vllm_router-0.2.2-cp38-abi3-manylinux_2_28_x86_64.whl

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

# 1. Checkout at the pinned commit.
if [ ! -d "$PRIME_RL/.git" ]; then
  git clone https://github.com/PrimeIntellect-ai/prime-rl.git "$PRIME_RL"
fi
cd "$PRIME_RL"
git fetch -q origin "$PRIME_RL_COMMIT" 2>/dev/null || true
git checkout -q "$PRIME_RL_COMMIT"

# 2. Submodules: their URLs are SSH (git@github.com:...); rewrite to HTTPS for this command only.
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive \
  -- deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config deps/prime-kernels

# 3. Dependencies. `--all-extras` fails: mooncake-transfer-engine only ships glibc>=2.35 wheels
#    and is not needed (KV offload). We need gpu (torch, vLLM, flash-linear-attention for
#    Qwen3.5), flash-attn, and kernels (prime_kernels, imported by the trainer).
uv sync --inexact --extra gpu --extra flash-attn --extra kernels \
  --no-install-package mooncake-transfer-engine

# 4. The launcher starts PrimeIntellect's vllm-router fork (v0.2.2); the PyPI release (0.1.x)
#    lacks the flags it passes.
uv pip install --python .venv/bin/python "vllm-router @ $ROUTER_WHEEL"

# 5. Our fix for prime-rl issue #3700 (Qwen3.5-0.8B/2B/4B lm_head never loaded with tied
#    embeddings -> uniform logits, zero gradients). Skip if upstream merged a fix.
if ! grep -q "Tie the output layer to the input embedding" src/prime_rl/trainer/models/qwen3_5/modeling_qwen3_5.py; then
  git apply "$MAR_REPO/infra/time_aware/prime_rl_qwen35_tied_head.patch"
fi

# 6. Our verifiers compaction fix (deps/verifiers is a submodule, so patch it there):
#    accept a summary that comes with a stray tool call, keep the task statement across
#    compaction, and fall back to truncation instead of raising CompactionFailed. Errored
#    rollouts are dropped from the batch, so the crash removed the longest rollouts from
#    training (8.8-22% of rollouts per step in the first H1 run). Oct 30 version: the summary
#    request also shrinks the last turn's tool results (VF_SUMMARY_TAIL_TOOL_BYTES, 8 KB), so
#    a branch stays within threshold + one turn + 8 KB + the summary (it reached ~46k tokens).
#    An install with the older version is reverted and re-patched.
if ! grep -q "shrink_trailing_tool_results" deps/verifiers/verifiers/v1/harnesses/utils/compaction.py; then
  git -C deps/verifiers checkout -- verifiers/v1/harnesses/utils/compaction.py
  git -C deps/verifiers apply "$MAR_REPO/infra/time_aware/verifiers_compaction_fallback.patch"
fi

# 6b. Resource caps for the bash harness's commands (output to a 64 MB-capped temp file instead of
#     memory, 32 GB address space per command). Without them one rollout's print loop grew the
#     harness process to ~900 GB and exhausted a shared babel node (Oct 26).
if ! grep -q "BASH_MAX_MEMORY_BYTES" deps/verifiers/verifiers/v1/harnesses/utils/core.py; then
  git -C deps/verifiers apply "$MAR_REPO/infra/time_aware/verifiers_bash_limits.patch"
fi

# 6b'. Agent-initiated flush for the flush-tool arm (Oct 30): a tool result starting with
#      [[TA_FLUSH]] makes the bash harness restart its conversation from the system prompt plus
#      the task and the tool's text (needs 6b first: the patch is relative to it).
if ! grep -q "FLUSH_MARKER" deps/verifiers/verifiers/v1/harnesses/utils/core.py; then
  git -C deps/verifiers apply "$MAR_REPO/infra/time_aware/verifiers_flush.patch"
fi
# 6b''. Harness Forcing (Nov 20): with TA_CONTINUE_ON_TEXT=<n> in the harness env, a text-only reply does not
#      end the run; the loop continues (up to n times) with a message the task rewrites. Needs 6b first.
if ! grep -q "TA_CONTINUE" deps/verifiers/verifiers/v1/harnesses/utils/core.py; then
  git -C deps/verifiers apply "$MAR_REPO/infra/time_aware/verifiers_continue.patch"
fi
# 6b"'. Harness Forcing, live forced tool calls (Nov 21): a tool result containing [[TA_FORCE_TOOL:<name>]] makes
#      the next model call use tool_choice=<name>; the marker is stripped. Needs the continue patch first.
if ! grep -q "FORCE_TOOL_PREFIX" deps/verifiers/verifiers/v1/harnesses/utils/core.py; then
  git -C deps/verifiers apply "$MAR_REPO/infra/time_aware/verifiers_forcetool.patch"
fi
# 6b2. Harness Forcing by resampling (Nov 22): a tool result of a turn's first call carrying [[TA_RESAMPLE:<name>]]
#      discards that turn and asks the model again forcing <name> (forecast before a full evaluation); with
#      TA_RESAMPLE_ON_TEXT=<n> a text-only reply is discarded and asked again with a tool call required, instead of a
#      continuation message. Needs the force-tool patch first.
if ! grep -q "RESAMPLE_PREFIX" deps/verifiers/verifiers/v1/harnesses/utils/core.py; then
  git -C deps/verifiers apply "$MAR_REPO/infra/time_aware/verifiers_resample.patch"
fi

# 9. The time-aware environment, editable.
uv pip install --python .venv/bin/python -e "$MAR_REPO/environments/time_aware"

.venv/bin/python - <<'PY'
import torch, vllm, verifiers, prime_rl, time_aware
print("ok: torch", torch.__version__, "cuda", torch.cuda.is_available(), "| vllm", vllm.__version__)
PY
echo "prime-rl ready at $PRIME_RL"
