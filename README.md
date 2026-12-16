# Harness Forcing

Code for the blog post [Harness Forcing: A new axis for self-distillation](https://atharva-naik.github.io/blog/harness-forcing/)
(Naik, Helff, Kapoor, Gandhi, Zhang, Svegliato, Rose and Mortensen, 2026).
The student adapter is on Hugging Face:
[atharva-naik-1/harness-forcing-qwen3.5-27b-student](https://huggingface.co/atharva-naik-1/harness-forcing-qwen3.5-27b-student).

Harness Forcing teaches a model a behavior it does not show on its own. When a trigger fires, computed only from the
agent's own context by a rule or by an LLM judge, the harness forces the behavior: it requires a specific tool call, or
discards the turn and samples it again with the tool required. The model writes the content of every forced action. A
rewriting pass, run by the same model, then removes the traces of the harness, and the model is fine-tuned on the
rewritten trajectories. The student runs in an ordinary harness with the same tools and no triggers.

The case study is time management for auto-research agents on [MLS-Bench](https://arxiv.org/abs/2605.08678)
(Qwen3.5-27B and Qwen3.8-27B, 5-hour budget). The agent learns to forecast before full evaluations
(`forecast`), reflect after them (`reflect`) and restart from a fresh context when its progress plateaus (`flush`).

## Layout

```
environments/time_aware/          the taskset and the time-management toolset (a verifiers environment)
  time_aware/taskset.py           MLS-Bench tasks under a time budget, scoring, metrics
  time_aware/servers/time_tools.py  run_job, forecast, reflect, flush, submit, and the forcing triggers
  time_aware/forcing.py           forcing switches, the tools-offered prompt, the student prompt swap
  time_aware/judge.py             the plateau judge (the policy model as an impatient senior researcher)
  time_aware/domains/mlsbench.py  MLS-Bench task loading, visible evaluation jobs, held-out scoring
  configs/                        the evaluation and SFT configs (see Conditions)
  tests/
infra/time_aware/                 setup scripts and the verifiers patches the forcing harness needs
scripts/time_aware/mlsbench/      provisioning, task images, the experiment planner and result analysis
scripts/time_aware/distill/       rollout checks, segmentation, the trajectory rewriter, dataset builder, SFT
examples/                         an example experiment plan
```

## Conditions

| Condition | Config |
|---|---|
| Plain harness (no time-management tools) | `eval_mlsbench_lite.toml` (Qwen3.8: `_q38`) |
| Tools offered (same tools, no triggers) | `eval_mlsbench_tools.toml` (Qwen3.8: `_q38`) |
| Harness Forcing | `eval_mlsbench_forcing_v5e.toml` (Qwen3.8: `_q38`) |
| Student (fine-tuned, tools offered, no forcing) | `eval_mlsbench_tools.toml` with the LoRA adapter |
| Training rollouts (30 non-Lite tasks x 3) | `eval_mlsbench_forcing_v5e.toml` |

`eval_mlsbench_forcing_v5e.toml` is `eval_mlsbench_forcing_v5d.toml` plus `fixes_v5e`; the tools-offered configs are
derived from the v5d forcing config with every trigger off (checked by `tests/test_tools_offered.py`). We checked
that the configs here match the rendered configs of the runs reported in the post.

## Setup

The runs used Linux sandboxes with H100 80GB GPUs, [Apptainer](https://apptainer.org) for the rollout containers and
[uv](https://docs.astral.sh/uv/). Paths default to `/tmp/mar_rl` (`MAR_SCRATCH`); see `infra/time_aware/site.env.example`
and `site.env.chalk` (the settings we used on [Chalk](https://chalk.ai)).

1. **prime-rl and verifiers** (vLLM serving, the agent harness): `bash infra/time_aware/setup_prime_rl.sh`. It checks out
   prime-rl at a pinned commit and applies our verifiers patches: forced tool calls (`[[TA_FORCE_TOOL:x]]`),
   resampling (`[[TA_RESAMPLE:x]]`), the restart (`[[TA_FLUSH]]`), continuation on text-only replies, compaction and
   resource-limit fixes, and directory images under gVisor.
2. **MLS-Bench** at the pinned commit and its task images: `scripts/time_aware/mlsbench/chalk_provision.sh` (see the
   script for the commit and the steps), `chalk_build_images.sh` and `chalk_build_task_images.sh`.
3. **SFT** (separate install of upstream prime-rl, training only): `bash infra/time_aware/setup_prime_rl_sft.sh`.

## Running the evaluation

Experiments are described by a plan (servers, task GPUs, arms, tasks); `lite_plan.py` schedules every (arm, task) job,
starts the model servers and is restartable:

```bash
source scripts/time_aware/mlsbench/mlsbench_env.sh
PYTHONPATH=environments/time_aware python scripts/time_aware/mlsbench/lite_plan.py examples/plan_lite29_qwen35.json
```

`examples/plan_lite29_qwen35.json` runs the four Qwen3.5-27B conditions on the 29 MLS-Bench-Lite tasks (cv-vae-loss is
left out: its evaluation needs eight GPUs besides the model server). Results: `scripts/time_aware/mlsbench/lite_results.py`.

## Distillation

```bash
# 1. forced rollouts on the training tasks: a plan whose arms use eval_mlsbench_forcing_v5e.toml (3 rollouts per task)
# 2. acceptance checks (most of the budget used, at least two full evaluations, no broken edit rules)
python scripts/time_aware/distill/check_rollouts.py --rollouts <run dirs> --out accepted.json
# 3. rewrite: the policy model removes harness traces, segment by segment (served at --base-url)
python scripts/time_aware/distill/chunked_rewrite.py --rollouts <run dirs> --accepted accepted.json --out rewrite/
# 4. build the SFT dataset (the forced prompt is swapped for the tools-offered prompt)
python scripts/time_aware/distill/build_sft_dataset.py --segments rewrite/segments.jsonl --out data/ \
    --forced-config eval_mlsbench_forcing_v5e.toml
# 5. LoRA SFT (rank 32, 3 epochs; keep the checkpoint with the lowest validation loss)
SEQ_LEN=163840 scripts/time_aware/distill/run_sft.sh data/ student 4 3
```

## Notes

- The package was first written for several task domains; only MLS-Bench is included here. A few code paths for
  job-based domains remain and are not used by the MLS-Bench configs.
- Scripts and comments carry dated notes from development; they record why a setting was chosen.
- Tests: `pytest environments/time_aware/tests scripts/time_aware/distill/tests` (Linux; one test needs GNU
  `timeout`).

## Citation

```bibtex
@misc{naik2026harnessforcing1,
  title  = {Harness Forcing: A New Axis for Self-Distillation},
  author = {Naik, Atharva and Helff, Lukas and Kapoor, Krish and Gandhi, Shubham and Zhang, Ivan and
            Svegliato, Justin and Rose, Carolyn and Mortensen, David},
  year   = {2026},
  month  = dec,
  url    = {https://atharva-naik.github.io/blog/harness-forcing}
}
```

## License

MIT (see LICENSE).
