#!/bin/bash
# Offline grid evaluation of one checkpoint: start an inference server on a free GPU, load
# the LoRA adapter (or use the base model), run environments/time_aware/configs/eval_grid.toml,
# then stop the server. Summarise with scripts/time_aware/grid_report.py.
#
#   source infra/time_aware/site.env
#   scripts/time_aware/grid_eval.sh <label> <adapter_dir|base> <out_dir> [gpu]
#   GRID_CONFIG=eval_grid_think.toml scripts/time_aware/grid_eval.sh ...   # thinking-on runs (H1-v2)
#
#   <label>        name of this checkpoint in the outputs, e.g. h1v2-step40
#   <adapter_dir>  a LoRA adapter directory (adapter_config.json + adapter_model.safetensors),
#                  e.g. <run>/broadcasts/step_40 or a copy of it; "base" for the untrained model
#
# The server mirrors the training runs' inference settings (Qwen3.5-4B, qwen3 reasoning and
# qwen3_coder tool parsers, fp32 lm_head, LoRA rank 32). GRID_MODEL (default Qwen/Qwen3.5-4B),
# GRID_TP (tensor-parallel size, default 1; gpu is then a list, e.g. 0,1) and GRID_LORA (default 1;
# 0 serves the base model under its own name, for base-model evals of larger models) change that. Ports default to 8200 (router) and
# 8300 (engine) so a training run on 8000/8100 is unaffected. The env package is taken from
# this checkout via PYTHONPATH, so evaluating does not touch the editable install that a
# live training run uses.
set -euo pipefail
: "${MAR_REPO:?source infra/time_aware/site.env first}"
label=$1; adapter=$2; out=$3; gpu=${4:-0}
here=$(cd "$(dirname "$0")/../.." && pwd)
base_model=${GRID_MODEL:-Qwen/Qwen3.5-4B}; tp=${GRID_TP:-1}; lora=${GRID_LORA:-1}
export GRID_PORT=${GRID_PORT:-8200}
export GRID_BASE_URL=${GRID_BASE_URL:-http://localhost:$GRID_PORT/v1}   # configs that use it (MLS-Bench)
backend=${GRID_BACKEND_PORT:-8300}
export PYTHONPATH=$here/environments/time_aware${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"

# GRID_REASONING_CONFIG (optional): vLLM's --reasoning-config, which per-request
# thinking_token_budget needs (the MLS-Bench evals, which run with thinking on as the paper does).
extra=()
[ -n "${GRID_REASONING_CONFIG:-}" ] && extra+=(--vllm.reasoning-config "$GRID_REASONING_CONFIG")
[ "$lora" = 1 ] && extra+=(--vllm.enable-lora True --vllm.max-lora-rank 32)
[ "$tp" != 1 ] && extra+=(--vllm.tensor-parallel-size "$tp")
[ "$lora" = 1 ] || [ "$adapter" = base ] || { echo "GRID_LORA=0 cannot load adapter $adapter"; exit 1; }
if [ "${GRID_SERVER_RUNNING:-0}" != 1 ]; then
  # GRID_SERVER_RUNNING=1: a caller already serves the model on GRID_PORT (several evals share one
  # server, e.g. the MLS-Bench GPU phases); this script then neither starts nor stops it.
  CUDA_VISIBLE_DEVICES=$gpu nohup inference --vllm.model "$base_model" \
    --vllm.tool-call-parser qwen3_coder --vllm.reasoning-parser qwen3 --enable-fp32-lm-head True \
    --server.port "$GRID_PORT" --backend-port "$backend" "${extra[@]}" \
    > "$out/inference.log" 2>&1 &
  server=$!
  echo "$server" > "$out/INFERENCE_PID"
  trap 'kill "$server" 2>/dev/null || true' EXIT
fi

for _ in $(seq 1 120); do
  curl -sf "$GRID_BASE_URL/models" >/dev/null && break
  sleep 10
done
curl -sf "$GRID_BASE_URL/models" >/dev/null || { echo "server did not start; see $out/inference.log"; exit 1; }

model=$base_model-base  # with LoRA enabled, prime-rl's inference serves the base model as <model>-base
[ "$lora" = 1 ] || model=$base_model
if [ "$adapter" != base ]; then
  model=$label
  # several evals can share one server (MLS-Bench sweeps): an adapter another eval loaded is fine
  curl -sf "$GRID_BASE_URL/models" | grep -q "\"$label\"" ||
    curl -sf -X POST "http://localhost:$backend/load_lora_adapter" -H 'Content-Type: application/json' \
      -d "{\"lora_name\": \"$label\", \"lora_path\": \"$(realpath "$adapter")\"}" ||
    curl -sf "$GRID_BASE_URL/models" | grep -q "\"$label\"" ||
    { echo "could not load adapter $adapter"; exit 1; }
fi

cfg=$out/eval_grid.rendered.toml
python3 -c 'import os,re,sys; s=open(sys.argv[1]).read(); print(re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), s), end="")' \
  "$here/environments/time_aware/configs/${GRID_CONFIG:-eval_grid.toml}" > "$cfg"
# a ${VAR} left unrendered (unset in the environment) would only fail later, as a TOML error
left=$(grep -v '^\s*#' "$cfg" | grep -o '\${[A-Za-z_][A-Za-z0-9_]*}' | sort -u | tr '\n' ' ' || true)  # no match: grep exits 1
[ -z "$left" ] || { echo "unset in the environment: $left(config $cfg)"; exit 1; }
LOCAL_KEY=${LOCAL_KEY:-x} "$VIRTUAL_ENV/bin/eval" @ "$cfg" -m "$model" --output-dir "$out" \
  --run.name "$label" > "$out/eval.log" 2>&1
echo "grid eval done: $out (label $label)"
