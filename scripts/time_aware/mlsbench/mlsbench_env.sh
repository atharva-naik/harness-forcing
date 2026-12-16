# Sourced by chalk_eval.sh and chalk_eval_gpu.sh (MLS-Bench Chalk sandbox, unprivileged user, from
# the repo root): paths, container environment and eval settings shared by every phase.
set +u; source infra/time_aware/site.env.chalk; set -u
export TIME_AWARE_MLSBENCH_DIR=$MAR_SCRATCH/mlsbench/MLS-Bench/harbor/tasks-docker
export TIME_AWARE_MLSBENCH_IMAGES=$MAR_SCRATCH/mlsbench/images
export TIME_AWARE_MLSBENCH_WORK=$MAR_SCRATCH/mlsbench/jobs
# The agent's shell commands: MLS-Bench tasks declare 32-64 GB of RAM, so the default 4 GB
# per-command cap (site.env.chalk) would fail ordinary work; 32 GB is babel's cap. GPU phases
# lift this address-space cap (CUDA reserves far more address space than it uses) and cap each
# container's resident memory instead (chalk_eval_gpu.sh: rollout_mem_watch.py).
mem=${MLSBENCH_BASH_MAX_MEMORY_BYTES:-$((32 * 1024 ** 3))}
export VF_BASH_MAX_MEMORY_BYTES=$mem APPTAINERENV_VF_BASH_MAX_MEMORY_BYTES=$mem
# Task images keep their caches in $HOME, a small tmpfs in a contained instance; move them to the
# rollout's disk-backed /tmp, as our own image does (infra/time_aware/time_aware.def).
export APPTAINERENV_UV_CACHE_DIR=/tmp/uv-cache APPTAINERENV_XDG_CACHE_HOME=/tmp/xdg-cache \
  APPTAINERENV_PIP_CACHE_DIR=/tmp/pip-cache APPTAINERENV_HF_HOME=/tmp/hf-home APPTAINERENV_TORCH_HOME=/tmp/torch-home
export GRID_CONFIG=${GRID_CONFIG:-eval_mlsbench_lite.toml}   # a plan arm's "config" overrides it (lite_plan.py)
export MLSBENCH_KEEP_SCORING=1   # keep final-scoring dirs (jobs/score-*) to audit valid zeros
# The bash harness installs uv inside the container when the image has none, through pip or a curl
# download; in the qlib image both failed (quant-concept-drift, Nov 4). Bind the host's uv instead (a
# static binary; harness tooling, not part of the task). chalk_eval_gpu.sh adds per-task binds.
export MLSBENCH_UV_BIND="$(command -v uv):/usr/local/bin/uv:ro"
export APPTAINER_BIND=$MLSBENCH_UV_BIND
# Budget = each task's agent timeout (5 h for every Lite task, as in the paper) x MLSBENCH_BUDGET_SCALE:
# 1 for the paper's setting, 0.2 and 2 for the 1 h and 10 h arms of the budget sweep. The rollout (and
# a single tool call, i.e. a job) may run 30 min past the budget: a job started near the end finishes
# and the auto-submission happens; held-out scoring runs after the rollout.
export MLSBENCH_BUDGET_SCALE=${MLSBENCH_BUDGET_SCALE:-1}
# Thinking on, as the paper runs every model; false for adapters trained with thinking off (Nov 14) and their
# base comparison. The prompt's Time Budget section mentions thinking only when it is on.
export MLSBENCH_THINKING=${MLSBENCH_THINKING:-true}
export MLSBENCH_ROLLOUT_TIMEOUT=$(awk -v s="$MLSBENCH_BUDGET_SCALE" 'BEGIN { printf "%d", 18000 * s + 1800 }')
# Thinking on with a 10,000-token thinking budget (configs/eval_mlsbench_lite.toml), as the paper
# runs every model (Section 4.1). vLLM builds its reasoning config from the server's
# --reasoning-parser; passing --reasoning-config through prime-rl's launcher fails (Nov 1: the
# launcher hands vLLM a dict where it expects a ReasoningConfig).
mkdir -p "$TIME_AWARE_MLSBENCH_WORK"
