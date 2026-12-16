#!/bin/bash
# LoRA SFT of Qwen3.5-27B on a built data-A dataset (blog experiment 3), with a PEFT adapter at every checkpoint.
#
#   scripts/time_aware/distill/run_sft.sh <dataset dir> <run name> [GPUS] [EPOCHS] [extra prime-rl flags ...]
#     e.g. scripts/time_aware/distill/run_sft.sh /tmp/mar_rl/sft/data/dataA_v1 dataA_v1 4 3
#
# Run from the repo root as the mar user, on a sandbox whose GPUs are free (CUDA_VISIBLE_DEVICES selects them).
# max_steps = EPOCHS x ceil(train tokens / (seq_len x batch_size)), from <dataset>/stats.json; prime-rl packs samples
# into seq_len-token sequences. Output: /tmp/mar_rl/sft/<run name>/ (logs, checkpoints, adapters/step_<N>/); log
# /tmp/mar_rl/sft/<run name>.log. The adapter to evaluate is the last one, or the one with the lowest validation loss.
# Env overrides: MAX_STEPS (instead of the computed count), SEQ_LEN (model, data and validation seq_len, and the step
# count; Nov 30: 163840 for data A v5e, whose longest sample is 157,294 tokens, as 262144 needs ~240 GB of host RAM).
set -euo pipefail
data=${1:?dataset dir}; name=${2:?run name}; gpus=${3:-4}; epochs=${4:-3}; shift $(( $# < 4 ? $# : 4 ))
cfg=${SFT_CONFIG:-environments/time_aware/configs/sft_qwen35_27b_dataA.toml}
PY=${SFT_PY:-/tmp/mar_rl/prime-rl-sft/.venv/bin/python}   # upstream prime-rl, training only (infra/time_aware/setup_prime_rl_sft.sh)
export PATH=$(dirname $PY):$PATH   # the launcher runs torchrun from the venv
seq_len=${SEQ_LEN:-$(grep -m1 '^seq_len' $cfg | tr -dc 0-9)};   # SEQ_LEN also sets the step count (Nov 30)
 batch=$(awk '/^\[data\]/{f=1} f&&/^batch_size/{print $3; exit}' $cfg)
steps=$($PY - "$data" "$seq_len" "$batch" "$epochs" <<'EOF'
import json, math, sys
d, seq, batch, ep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rows = [json.loads(l) for l in open(f"{d}/train.jsonl") if l.strip()]
tok = sum(r["n_tokens"] for r in rows)
print(max(1, ep * math.ceil(tok / (seq * batch))))
EOF
)
steps=${MAX_STEPS:-$steps}
warm=(); [ "$steps" -le 5 ] && warm=(--scheduler.warmup-steps 0)   # the config warms up 5 steps; prime-rl needs fewer than max_steps
seq_flags=(); [ -n "${SEQ_LEN:-}" ] && seq_flags=(--model.seq-len $SEQ_LEN --data.seq-len $SEQ_LEN --val.data.seq-len $SEQ_LEN)
R=${SFT_ROOT:-/tmp/mar_rl/sft}; out=$R/$name; mkdir -p $R   # SFT_ROOT (Dec 12): babel keeps runs on /scratch
# the dataset dir goes into a copy of the config (prime-rl's CLI cannot index the [[data.source]] lists)
run_cfg=$R/$name.toml; sed "s#^dataset = \".*\"#dataset = \"$data\"#" $cfg > $run_cfg
grep -q "dataset = \"$data\"" $run_cfg || { echo "could not set the dataset in $run_cfg"; exit 1; }
echo "$(date -u +%FT%TZ) SFT $name: data $data, $gpus GPUs, cp $gpus, $epochs epochs = $steps steps, out $out" | tee -a $R/$name.log
launch=(scripts/time_aware/distill/sft_adapters.py); [ "${SFT_PLAIN:-0}" = 1 ] && launch=(-m prime_rl.entrypoints.sft)   # SFT_PLAIN=1: stock launcher, no adapters (tests)
PYTHONPATH=scripts/time_aware/distill${PYTHONPATH:+:$PYTHONPATH} nohup $PY "${launch[@]}" @ $run_cfg \
  --output-dir $out --max-steps $steps \
  --deployment.num-train-gpus $gpus --model.cp $gpus "${seq_flags[@]}" "${warm[@]}" "$@" >> $R/$name.log 2>&1 &
echo $! > $R/$name.PID
echo "started PID $(cat $R/$name.PID); tail -f $R/$name.log"
