#!/bin/bash
# In an MLS-Bench Chalk sandbox, as the unprivileged user: serve the agent model for MLS-Bench evals
# (chalk_eval_gpu.sh, lite_queue.py), with the same inference settings as grid_eval.sh. Also used for
# a server in its own sandbox created with --port 8000 (MLSBENCH_SERVER_URL=<its Web URL>).
#
#   setsid -f bash scripts/time_aware/mlsbench/chalk_serve.sh <out_dir>
#
# GRID_MODEL (default Qwen/Qwen3.5-4B), GRID_TP (tensor-parallel size, default 1), GRID_LORA (default 1;
# 0 serves the base model under its own name), GRID_GPU_MEM_UTIL, SERVE_GPUS (default 0..GRID_TP-1), SERVE_PORT (8000),
# SERVE_BACKEND_PORT (8300). The server's PID (this script's: it execs) goes in $out/INFERENCE_PID.
set -euo pipefail
out=${1:?out dir}
cd "$(dirname "$0")/../../.."
set +u; source infra/time_aware/site.env.chalk; set -u
mkdir -p "$out"
tp=${GRID_TP:-1}
extra=()
[ "${GRID_LORA:-1}" = 1 ] && extra+=(--vllm.enable-lora True --vllm.max-lora-rank 32)
[ "$tp" != 1 ] && extra+=(--vllm.tensor-parallel-size "$tp")
# GRID_GPU_MEM_UTIL: vLLM's share of each of its GPUs (default 0.9); lower when a task shares the GPU
# (cv-vae-loss needs all 8 GPUs of a sandbox, so its server sits on one of them, Nov 14)
[ -n "${GRID_GPU_MEM_UTIL:-}" ] && extra+=(--vllm.gpu-memory-utilization "$GRID_GPU_MEM_UTIL")
# GRID_MAX_NUM_SEQS: with a small memory share, Qwen3.5's linear-attention (Mamba) cache has fewer blocks
# than vLLM's default 1,024 sequences, one per sequence, and the server refuses to start (Nov 16)
[ -n "${GRID_MAX_NUM_SEQS:-}" ] && extra+=(--vllm.max-num-seqs "$GRID_MAX_NUM_SEQS")
echo $$ > "$out/INFERENCE_PID"
CUDA_VISIBLE_DEVICES=${SERVE_GPUS:-$(seq -s, 0 $((tp - 1)))} exec inference --vllm.model "${GRID_MODEL:-Qwen/Qwen3.5-4B}" \
  --vllm.tool-call-parser qwen3_coder --vllm.reasoning-parser qwen3 --enable-fp32-lm-head True \
  --server.port "${SERVE_PORT:-8000}" --backend-port "${SERVE_BACKEND_PORT:-8300}" "${extra[@]}" \
  > "$out/inference.log" 2>&1
