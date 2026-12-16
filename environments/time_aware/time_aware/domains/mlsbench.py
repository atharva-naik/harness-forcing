"""MLS-Bench tasks as a time-aware domain (DRAFT): loading, workspace, prompt, jobs, scoring.

Tasks come from MLS-Bench's Harbor bundles (`harbor/tasks-docker/mls-bench__<task>/`):

    task.toml        resources (cpus, memory_mb, gpus) and the agent/verifier timeouts
    instruction.md   the task statement, kept section by section (only "Time Budget" is
                     replaced, by prompts.TIME_BUDGET)
    environment/     Dockerfile (FROM the per-package Harbor base image) + `_scaffold/`
    tests/           the official verifier: test.sh, score_task.py, meta/ (config.json with
                     the visible and hidden settings, parser.py, score_spec.py,
                     leaderboard.csv, pristine files) and eval/ (the eval scripts)
    solution/        the oracle (strongest baseline's edit ops)

Nothing under tests/ or solution/ is ever written to the agent's workspace. Only the
scaffold is (the Dockerfile's `COPY _scaffold/ /workspace/`); the package source comes
from the image's own /workspace, which the Apptainer runtime copies into the rollout's
workspace.

Two things run outside the agent's container, each in a fresh `apptainer exec` of the
task's image with the same containment flags as the rollout runtime:

* `run_full_job`: the visible evaluation, i.e. the official `score_task.py` guard,
  run-evals and score steps restricted to the visible settings (hidden test_cmds
  removed from the config, their scripts not staged), on a copy of the agent's
  workspace. The agent's code never runs with the leaderboard, parser, score spec,
  pristine files or hidden-setting generators mounted: inputs are materialised by the
  official `_inputgen/apply.py` in a step that runs no agent code, and scoring runs in a
  step that does not execute the workspace. The job is charged its real wall time
  (scale 1, no setup cost, no noise).
* `heldout_score`: the official verifier, `tests/test.sh` unchanged, over visible and
  hidden settings, on a fresh workspace (image + scaffold) with the submitted files
  applied. S is its `reward.txt` (the official combined_score in [0, 1]).

The submitted "solution" is a JSON snapshot of the workspace's changes under the guarded
package directories (`snapshot_solution`), so the scorer sees what Harbor's verifier
would have seen in the agent's final workspace.

TODO(debug mode): there is no `run_job(mode="debug")` for MLS-Bench yet. The user has not
decided what a cheaper, noisier MLS-Bench check should be (fewer epochs? a data subsample?
one setting?), and any choice changes the benchmark's own scripts. `run_full_job` refuses
debug mode with DEBUG_UNAVAILABLE, and the shared TIME_BUDGET text still describes a debug
mode -- both must be settled before this domain is registered in taskset.DOMAINS.

Not registered in taskset.DOMAINS yet; see docs/time_aware/MLSBENCH.md for the wiring
that is still missing (per-task image and resources, submit, auto-submit registry).
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

BUNDLES_DIR = os.environ.get(
    "TIME_AWARE_MLSBENCH_DIR", "/scratch/mar_rl/mlsbench/MLS-Bench/harbor/tasks-docker")
IMAGES_DIR = os.environ.get("TIME_AWARE_MLSBENCH_IMAGES", "/scratch/mar_rl/mlsbench/images")
WORK_ROOT = os.environ.get("TIME_AWARE_MLSBENCH_WORK", "/scratch/mar_rl/mlsbench/jobs")

# MLS-Bench-Lite: harbor/run-modal-lite.yaml (= run-daytona-lite.yaml) at MLS-Bench commit
# b873944969c53b01e4ee6e843c77767b8c702485.
LITE = (
    "llm-dllm-demask-strategy", "llm-pretrain-optimizer", "llm-rl-importance-sampling",
    "jepa-planning", "robo-diffusion-guidance", "robo-diffusion-policy",
    "robo-humanoid-sim2real-algo", "robomimic-bc-loss", "rl-value-discrete",
    "cv-3dgs-densification", "cv-dbm-sampler", "cv-vae-loss", "llm-ptq-algorithm",
    "llm-qat-algorithm", "mlsys-sparse-attention-inference",
    "ai4bio-mutation-effect-prediction", "ai4sci-inverse-diffusion-algo",
    "ai4sci-pla-binding-affinity", "optimization-multi-objective",
    "optimization-variance-reduction", "ml-clustering-algorithm",
    "ml-dimensionality-reduction", "cv-pooling-aggregation", "dl-activation-function",
    "quant-concept-drift", "ts-exogenous-forecast", "ts-imputation",
    "causal-discovery-discrete", "graph-generation", "security-membership-inference-defense",
)

JOB_TIME_SCALE = 1.0  # simulated seconds per real second of a full job
DEBUG_UNAVAILABLE = ("The job was not run: MLS-Bench tasks have no debug mode yet. Use "
                     'run_job(command="evaluate", mode="full"). No time was charged.')

# Same containment as the verifiers Apptainer runtime (sandbox.CONTAINMENT). `bind-paths`
# must stay disabled: this site binds host /opt and /scratch into every container, and
# host /opt would hide the images' /opt/conda and /opt/mlsbench. Disabling it also drops
# /etc/resolv.conf and /etc/hosts (no DNS), so they are bound back when a task allows
# internet access.
CONTAINMENT = ["--containall", "--cleanenv", "--no-mount", "cwd,hostfs,bind-paths", "--no-eval",
               "--writable-tmpfs"]
if os.environ.get("VF_APPTAINER_WRITABLE_TMPFS", "1") == "0":
    # Chalk (gVisor): no overlay, so no --writable-tmpfs (as in the rollout runtime,
    # infra/time_aware/verifiers_apptainer_gvisor.patch). Writes go to the bound workspace,
    # /logs and the --workdir-backed /tmp and /var/tmp.
    CONTAINMENT.remove("--writable-tmpfs")
NETWORK_BINDS = ["/etc/resolv.conf:/etc/resolv.conf:ro", "/etc/hosts:/etc/hosts:ro"]

# Verifier files the agent's code must not be able to read while it runs in a visible job.
_SCORING_ONLY = ("leaderboard.csv", "score_spec.py", "parser.py", "dgp.py", "pristine",
                 "pristine_manifest.json", "oracle_cmd_overrides.token", "gen_withheld.py",
                 "holdout_paths.json")
# Files that must never reach the workspace (a check on the scaffold, not a filter).
_NEVER_IN_WORKSPACE = {"leaderboard.csv", "score_spec.py", "parser.py", "dgp.py",
                       "baseline_edit_ops.json", "oracle_cmd_overrides.json"}

MAX_SOLUTION_FILE_BYTES = 1_000_000
MAX_SOLUTION_BYTES = 8_000_000
_SKIP_PARTS = {".git", "__pycache__", ".taskkit"}


# --------------------------------------------------------------------------- loading

def bundle_dir(task: str, bundles_dir: str = BUNDLES_DIR) -> Path:
    return Path(bundles_dir) / f"mls-bench__{task}"


def task_of(problem_or_id) -> str:
    pid = problem_or_id["id"] if isinstance(problem_or_id, dict) else str(problem_or_id)
    return pid.split("@", 1)[0].removeprefix("mlsbench-")


def unsupported_reason(bundle: Path, task_image: Path | None = None) -> str | None:
    """Why this adapter cannot run a bundle yet (None if it can). A bundle whose Dockerfile has
    build steps runs from its own task image once that is built
    (scripts/time_aware/mlsbench/chalk_build_task_images.sh)."""
    if task_image is not None and (task_image / ".complete").exists():
        return None
    dockerfile = (bundle / "environment" / "Dockerfile").read_text()
    if re.search(r"^\s*RUN\s", dockerfile, re.M):
        # e.g. ts-*: the per-task image downloads data and withholds test rows at build time
        return "the per-task Dockerfile has RUN steps (image must be built, not just pulled)"
    if (bundle / "environment" / "_workspace").exists():
        return "the bundle replaces /workspace (environment/_workspace)"
    return None


def parse_instruction(text: str) -> tuple[str, str, list[tuple[str, str]]]:
    """(header, title, [(section, body)]) of an MLS-Bench instruction.md.

    Layout: `# MLS-Bench: <id>`, `# <title>`, then `## <section>` blocks (bodies may hold
    `###` subsections and code fences, which stay inside their section)."""
    lines = text.splitlines()
    heads = [i for i, l in enumerate(lines) if l.startswith("# ")]
    if len(heads) < 2:
        raise ValueError("instruction.md: expected a '# MLS-Bench: <id>' header and a '# <title>'")
    header, title = lines[heads[0]][2:].strip(), lines[heads[1]][2:].strip()
    sections: list[tuple[str, list[str]]] = []
    fence = False
    for l in lines[heads[1] + 1:]:
        if l.lstrip().startswith("```"):
            fence = not fence
        if not fence and l.startswith("## "):
            sections.append((l[3:].strip(), []))
        elif sections:
            sections[-1][1].append(l)
    return header, title, [(n, "\n".join(b).strip()) for n, b in sections]


def _secs(t) -> int | None:
    parts = str(t or "").split(":")
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]) if len(parts) == 3 else None
    except ValueError:
        return None


def _dockerfile_env(dockerfile: str) -> dict[str, str]:
    """`ENV K=V ...` settings of the per-task Dockerfile (thread pinning, PYTHONPATH, HOME).
    They are not in the base image the SIF is pulled from."""
    env: dict[str, str] = {}
    for m in re.finditer(r"^ENV\s+((?:.*\\\n)*.*)$", dockerfile, re.M):
        for k, v in re.findall(r'(\w+)=("[^"]*"|\S+)', m.group(1).replace("\\\n", " ")):
            if "${" not in v:  # `--no-eval` passes values literally; skip PATH-style appends
                env[k] = v.strip('"')
    return env


# Image paths a package writes at run time. A Docker container has a writable layer; our Apptainer
# directory images are read-only for the unprivileged eval user (no overlay on gVisor), so each
# container gets a private writable copy of these directories bound over the originals
# (writable_binds). mujoco_py takes a build lock in its generated/ directory on import, and without
# it every CleanDiffuser eval failed with PermissionError (Nov 4, robo-diffusion-policy's oracle).
# A path the image lacks gets a fresh empty directory (Docker's root can mkdir anywhere).
WRITABLE_DIRS = {
    "CleanDiffuser": ["/opt/conda/lib/python3.11/site-packages/mujoco_py/generated"],
    # transformers writes trust_remote_code modules under HF_HOME (llm-dllm-demask-strategy, Nov 4)
    "LLaDA": ["/opt/huggingface/modules"],
    # sample.sh runs `mkdir -p /data/...` for its outputs (cv-dbm-sampler, Nov 4)
    "dbim-codebase": ["/data"],
}


def writable_binds(problem: dict, dest: Path) -> list[str]:
    """`host:container` binds of fresh writable copies (under `dest`) of the package's WRITABLE_DIRS."""
    binds = []
    for i, d in enumerate(WRITABLE_DIRS.get(problem.get("package", ""), [])):
        src = Path(problem["image"]) / d.lstrip("/")
        dst = dest / f"writable_{i}"
        if not dst.exists():
            dst.mkdir(parents=True)
            if src.is_dir():
                subprocess.run(["cp", "-a", f"{src}/.", str(dst)], check=True)
                subprocess.run(["chmod", "-R", "u+w", str(dst)], check=False)
        binds.append(f"{dst}:{d}")
    return binds


def _task_image(images_dir: str, task: str) -> Path:
    """The task's own image: its Dockerfile replayed step by step (dockerfile_to_def.py), for
    bundles whose Dockerfile has build steps (data downloads, withheld test rows)."""
    return Path(images_dir) / f"mlsbench-task-{task}"


def _image_path(images_dir: str, pkg: str) -> str:
    """The package's image: a directory image (`apptainer build --sandbox`, for Chalk's gVisor,
    which cannot mount SIFs) if one exists, else the SIF."""
    d = Path(images_dir) / f"mlsbench-harbor-{pkg.lower()}"
    return str(d) if d.is_dir() else str(d) + ".sif"


def load_problem(task: str, bundles_dir: str = BUNDLES_DIR, images_dir: str = IMAGES_DIR) -> dict:
    b = bundle_dir(task, bundles_dir)
    toml = tomllib.loads((b / "task.toml").read_text())
    env, meta = toml["environment"], toml["metadata"]
    cfg = json.loads((b / "tests" / "meta" / "config.json").read_text())
    pkg = meta["mls_bench_package"]
    instruction = (b / "instruction.md").read_text()
    cmds = cfg.get("test_cmds", [])
    dockerfile = (b / "environment" / "Dockerfile").read_text()
    return {
        "id": f"mlsbench-{task}", "domain": "mlsbench", "difficulty": None,
        "task": task, "bundle": str(b), "package": pkg,
        "image": (str(_task_image(images_dir, task)) if (_task_image(images_dir, task) / ".complete").exists()
                  else _image_path(images_dir, pkg)),
        "image_ref": re.search(r"^FROM\s+(\S+)", dockerfile, re.M).group(1),
        "image_env": _dockerfile_env(dockerfile),
        "cpus": env.get("cpus"), "memory_mb": env.get("memory_mb"), "gpus": env.get("gpus", 0),
        "allow_internet": bool(env.get("allow_internet", False)),
        "agent_timeout_s": toml["agent"]["timeout_sec"],
        "verifier_timeout_s": toml["verifier"]["timeout_sec"],
        "workdir": (b / "tests" / "meta" / "workdir").read_text().strip() or "/workspace",
        "instruction": instruction,
        "editable": [{"file": f["filename"], "edit": f.get("edit", [])} for f in cfg.get("files", [])],
        "visible": [c["label"] for c in cmds if not c.get("hidden")],
        "hidden": [c["label"] for c in cmds if c.get("hidden")],
        "time_limits_s": {c["label"]: _secs(c.get("time")) for c in cmds},
        "seeds": cfg.get("seeds") or [42],
        "unsupported": unsupported_reason(b, _task_image(images_dir, task)),
    }


def load(bundles_dir: str = BUNDLES_DIR, tasks: tuple[str, ...] | None = None,
         max_gpus: int = 1, include_unsupported: bool = False,
         images_dir: str = IMAGES_DIR) -> list[dict]:
    """Problems for `tasks` (default: MLS-Bench-Lite), keeping those that need at most
    `max_gpus` GPUs and that this adapter can run. MLS-Bench is evaluation-only: there is
    no train split."""
    out = []
    for t in tasks or LITE:
        p = load_problem(t, bundles_dir, images_dir)
        if (p["gpus"] or 0) > max_gpus:
            continue
        if p["unsupported"] and not include_unsupported:
            continue
        out.append(p)
    return out


# --------------------------------------------------------------------------- workspace

def workspace_files(problem: dict) -> dict[str, bytes]:
    """The scaffold (`environment/_scaffold/`, the Dockerfile's `COPY _scaffold/ /workspace/`),
    written on top of the image's /workspace. Leaderboards, scorers, eval scripts and
    hidden settings live under tests/ and are never included."""
    root = Path(problem["bundle"]) / "environment" / "_scaffold"
    files: dict[str, bytes] = {}
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                if p.name in _NEVER_IN_WORKSPACE:
                    raise ValueError(f"{problem['id']}: scaffold contains verifier file {p.name}")
                files[p.relative_to(root).as_posix()] = p.read_bytes()
    return files


# --------------------------------------------------------------------------- prompt

def _evaluating_section(problem: dict) -> str:
    lim = problem["time_limits_s"]
    rows = "\n".join(f"- `{lab}` (time limit {lim[lab] // 60 if lim.get(lab) else '?'} min)"
                     for lab in problem["visible"])
    n_hidden = len(problem["hidden"])
    return (
        'Evaluate your workspace with `run_job(command="evaluate", mode="full")`. A full job '
        "runs the task's official evaluation scripts for the visible settings on a fresh copy "
        "of your workspace:\n\n"
        f"{rows}\n\n"
        "It reports each setting's metrics, the official score over the visible settings, any "
        "edits outside the allowed line ranges, and how long the job took. Jobs take real "
        "time, charged one to one, and the evaluation scripts and data exist only inside "
        "jobs. Your final score is the official score of your final workspace over these "
        f"settings and {n_hidden} held-out setting{'s' if n_hidden != 1 else ''} that you "
        "cannot run.")


def sections(problem: dict, workdir: str) -> tuple[str, str, list[tuple[str, str]]]:
    """(header, title, sections) from the task's own instruction.md, in its own order.
    Its "Time Budget" section is dropped (prompts.render appends the shared TIME_BUDGET),
    and an "Evaluating Candidates" section, as in the proxy prompts, goes before "Tips"."""
    header, title, secs = parse_instruction(problem["instruction"])
    if workdir != problem["workdir"]:
        raise ValueError(f"{problem['id']}: instruction is written for {problem['workdir']}, not {workdir}")
    secs = [(n, b) for n, b in secs if n.lower() != "time budget"]
    ev = ("Evaluating Candidates", _evaluating_section(problem))
    at = next((i for i, (n, _) in enumerate(secs) if n.lower() == "tips"), len(secs))
    return header, title, secs[:at] + [ev] + secs[at:]


# --------------------------------------------------------------------------- containers

# Harbor (Docker) shows a task container only its own GPUs; Apptainer's --nv shows every GPU on the
# host, and the verifier takes its GPUs from `nvidia-smi --query-gpu=index` (score_task.py,
# _visible_gpu_indices), so every task picked host GPU 0, where the model server runs (Nov 3). This
# wrapper, ahead of the real nvidia-smi on test.sh's PATH, shows only the task's own GPUs
# (CUDA_VISIBLE_DEVICES, set per eval by chalk_eval_gpu.sh): that query, `-L` (cv-dbm-sampler's
# sample.sh started one torchrun worker per listed GPU, 5 for 4 visible, Nov 4), and `-i <GPUs>`
# for every other call that does not choose GPUs itself.
_NVIDIA_SMI_WRAPPER = """#!/bin/sh
# MLS-Bench: show only this task's GPUs (CUDA_VISIBLE_DEVICES), as Docker would (domains/mlsbench.py)
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
  for a in "$@"; do
    case "$a" in
      --query-gpu=index) echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\\n'; exit 0 ;;
      -i|-i*|--id|--id=*) exec /usr/bin/nvidia-smi "$@" ;;
      -L|--list-gpus)
        /usr/bin/nvidia-smi -L | while read -r l; do n=${l#GPU }; n=${n%%:*}
          case ",$CUDA_VISIBLE_DEVICES," in *",$n,"*) echo "$l" ;; esac; done
        exit 0 ;;
    esac
  done
  exec /usr/bin/nvidia-smi -i "$CUDA_VISIBLE_DEVICES" "$@"
fi
exec /usr/bin/nvidia-smi "$@"
"""


def _nvidia_smi_wrapper() -> str:
    path = Path(WORK_ROOT) / "nvidia-smi-wrapper"
    if not path.exists() or path.read_text() != _NVIDIA_SMI_WRAPPER:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(_NVIDIA_SMI_WRAPPER)
        tmp.chmod(0o755)
        os.replace(tmp, path)
    return str(path)


def _apptainer(problem: dict, binds: list[str], session: Path, argv: list[str],
               env: dict[str, str] | None = None, cpu_list: str | None = None) -> list[str]:
    cmd = ["taskset", "-c", cpu_list] if cpu_list else []
    cmd += ["apptainer", "exec", *CONTAINMENT, "--workdir", str(session), "--pwd", problem["workdir"]]
    if problem.get("gpus"):
        cmd.append("--nv")  # the caller sets CUDA_VISIBLE_DEVICES (APPTAINERENV_), see _NVIDIA_SMI_WRAPPER
        binds = binds + [f"{_nvidia_smi_wrapper()}:/usr/local/bin/nvidia-smi:ro"]
    # HOME: the site does not mount home directories and the image has no /home/<user>, so
    # ~/.cache writes would fail; /tmp is disk-backed by --workdir. (The Dockerfiles' HOME=/root
    # assumes root; /root is read-only here.)
    for k, v in {**problem.get("image_env", {}), "HOME": "/tmp", **(env or {})}.items():
        cmd += ["--env", f"{k}={v}"]
    if not problem.get("gpus"):
        cmd += ["--env", "CUDA_VISIBLE_DEVICES="]
    # chalk_eval_gpu.sh binds the rollout container's copies through APPTAINER_BIND, which every
    # apptainer call of the eval inherits; add per-container copies only for paths it does not cover
    already = {b.split(":")[1] for b in os.environ.get("APPTAINER_BIND", "").split(",") if b.count(":") >= 1}
    binds = binds + [b for b in writable_binds(problem, session / "writable") if b.split(":")[1] not in already]
    for bnd in binds + (NETWORK_BINDS if problem.get("allow_internet") else []):
        cmd += ["--bind", bnd]
    return cmd + [problem["image"], *argv]


def _run(argv: list[str], timeout: float, log: Path) -> tuple[int, float]:
    """Run a command in its own session; on timeout stop the whole session (SIGTERM, then SIGKILL),
    not just the direct child: a cut-off eval's training processes otherwise kept holding the GPUs
    (Nov 4, a nanoGPT run outlived its job by 2 h)."""
    t0 = time.monotonic()
    with open(log, "ab") as fh:
        p = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            for sig, grace in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    p.wait(timeout=grace)
                    break
                except subprocess.TimeoutExpired:
                    continue
            rc = 124
    return rc, time.monotonic() - t0


def _rmtree(path: Path) -> None:
    """Remove a job dir. test.sh makes its meta copies read-only (`chmod -R a-w`), which as
    root does not stop deletion but as an unprivileged user does."""
    subprocess.run(["chmod", "-R", "u+w", str(path)], capture_output=True)
    shutil.rmtree(path, ignore_errors=True)


def _copytree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", "--reflink=auto", f"{src}/.", str(dst)], check=True)


def seed_workspace(problem: dict, dest: Path) -> None:
    """dest := the image's /workspace plus the scaffold (a fresh rollout's starting state).
    Cached per task under WORK_ROOT/seeds and reflink-copied from there."""
    cache = Path(WORK_ROOT) / "seeds" / problem["task"]
    Path(WORK_ROOT, "seeds").mkdir(parents=True, exist_ok=True)
    # One builder per task: rollouts of the same task are scored concurrently, and two builders
    # replacing the cache under each other broke the copy (Oct 31).
    with open(Path(WORK_ROOT) / "seeds" / f".{problem['task']}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (cache / ".complete").exists():
            tmp = Path(tempfile.mkdtemp(prefix=f"seed-{problem['task']}-", dir=Path(WORK_ROOT)))
            (tmp / "ws").mkdir()
            session = tmp / "session"
            session.mkdir()
            argv = ["apptainer", "exec", *CONTAINMENT, "--workdir", str(session),
                    "--bind", f"{tmp / 'ws'}:/vf-seed", problem["image"],
                    "sh", "-c", 'if [ -d "$1" ]; then cp -R -P "$1"/. /vf-seed/; fi', "seed",
                    problem["workdir"]]
            subprocess.run(argv, check=True, capture_output=True)
            for rel, data in workspace_files(problem).items():
                p = tmp / "ws" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            (tmp / "ws" / ".complete").write_text("")
            if cache.exists():
                shutil.rmtree(cache, ignore_errors=True)
            cache.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp / "ws", cache)
            shutil.rmtree(tmp, ignore_errors=True)
    _copytree(cache, dest)
    (dest / ".complete").unlink(missing_ok=True)


# --------------------------------------------------------------------------- visible job

_STUB_APPLY = ('import sys\nprint(f"[inputgen] inputs for {sys.argv[1]} were materialised '
               'before the agent program ran")\n')

# Mirrors the interpreter selection and environment hardening of tests/test.sh, then runs
# one official score_task.py step with the given arguments.
_STEP = r"""
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE PYTHONNOUSERSITE PYTHONIOENCODING \
      PYTHONHASHSEED LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT
# Apptainer's --nv provides the GPU driver libraries only through LD_LIBRARY_PATH (Docker puts them
# on the system library path), so restore exactly that directory, or torch falls back to the CPU.
[ -d /.singularity.d/libs ] && export LD_LIBRARY_PATH=/.singularity.d/libs
export PYTHONNOUSERSITE=1
for c in /opt/conda/bin/python3 /opt/conda/bin/python /opt/miniconda3/bin/python3 \
         /opt/miniconda3/bin/python /usr/local/bin/python3 /usr/bin/python3; do
  if [ -x "$c" ]; then PY="$c"; break; fi
done
PY=${PY:-$(command -v python3 || command -v python)}
export PATH="$(dirname "$PY"):$PATH" MLSBENCH_VERIFIER_PYTHON="$PY"
exec "$PY" -I "$@"
"""

# Official visible-only score: MLS-Bench's own spec and anchors with the hidden settings
# removed, exactly as mlsbench.agent.discover_agent._load_score_spec_safely builds the
# reward for its RL agent. Prints {"visible_score": x}.
_VISIBLE_SCORE = r"""
import copy, json, sys
sys.path.insert(0, "/tests/mlsbench_src")
from pathlib import Path
from mlsbench.scoring.anchors import BaselineAnchors
from mlsbench.scoring.evaluate import load_expanded_spec, score_record
meta, metrics_path, hidden = Path(sys.argv[1]), Path(sys.argv[2]), set(json.loads(sys.argv[3]))
mm = json.loads(metrics_path.read_text()).get("mean_metrics") or {}
anchors = BaselineAnchors(meta)
spec = load_expanded_spec(meta, anchors)
vis = copy.deepcopy(spec)
vis.settings = {n: s for n, s in vis.settings.items() if n not in hidden}
s = score_record(vis, mm, anchors) if (mm and vis.settings) else None
print("__VISIBLE__" + json.dumps({"visible_score": None if s is None or s != s else float(s)}))
"""


def check_settings(problem: dict, settings) -> tuple[list[str] | None, str | None]:
    """(selected visible settings or None for all, error message). Harness Forcing's cheap
    official check (tools.settings_subset): the agent picks which visible settings to run."""
    if settings is None or settings == [] or settings == "":
        return None, None
    if isinstance(settings, str):
        settings = [x.strip() for x in settings.split(",") if x.strip()]
    sel = [str(x) for x in settings]
    bad = [x for x in sel if x not in problem["visible"]]
    if bad:
        return None, (f"Unknown setting(s) {bad}. The visible settings are {problem['visible']}. "
                      "No job was run and no time was charged.")
    sel = [x for x in problem["visible"] if x in sel]  # task order, no duplicates
    return (None if len(sel) == len(problem["visible"]) else sel), None


def _stage_visible_tests(problem: dict, dest: Path, settings: list[str] | None = None) -> tuple[Path, Path]:
    """Two copies of the verifier: `full` (everything, for guard and score; the agent's
    code never runs with it) and `evalonly` (visible test_cmds and scripts, no scoring
    files, inputgen replaced by a stub once inputs are materialised). `settings`: run only
    these visible settings (the others are dropped like the hidden ones)."""
    src = Path(problem["bundle"]) / "tests"
    full, ev = dest / "tests_full", dest / "tests_eval"
    shutil.copytree(src, full)
    shutil.copytree(src, ev)
    cfg = json.loads((ev / "meta" / "config.json").read_text())
    keep = (lambda c: not c.get("hidden") and (settings is None or c.get("label") in settings))
    hidden_cmds = [c["cmd"] for c in cfg["test_cmds"] if not keep(c)]
    cfg["test_cmds"] = [c for c in cfg["test_cmds"] if keep(c)]
    # visible-only config for both run-evals and score (score only parses visible logs)
    for root in (full, ev):
        (root / "meta" / "config.visible.json").write_text(json.dumps(cfg, indent=2))
    (ev / "meta" / "config.json").write_text(json.dumps(cfg, indent=2))
    for rel in hidden_cmds:
        for base in (ev / "eval", ev / "meta"):
            (base / rel).unlink(missing_ok=True)
    drop = _SCORING_ONLY + (() if (ev / "meta" / "budget_check.py").exists() else ("edits",))
    for name in drop:  # edits/ (baselines, mid_edit.py) is needed only by budget_check.py
        p = ev / "meta" / name
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)
    return full, ev


def run_full_job(problem: dict, host_workspace: str, mode: str = "full",
                 cpu_list: str | None = None, timeout_s: float | None = None,
                 keep: bool = False, settings: list[str] | None = None) -> dict:
    """Run the visible evaluation on a copy of `host_workspace`; return a result record.

    Steps (each a fresh container of the task image): guard (official edit-range check);
    inputgen (official `_inputgen/apply.py`, no agent code); evals (official
    `score_task.py run-evals` with the visible test_cmds only); score (official
    `score_task.py score` for the per-setting metrics, plus the official visible-only
    combined score). Charged: total real wall time x JOB_TIME_SCALE. `settings` (from
    check_settings): evaluate only these visible settings; the score is the official combined
    score over them."""
    if mode != "full":
        return {"ran": False, "message": DEBUG_UNAVAILABLE, "charged_s": 0.0}
    Path(WORK_ROOT).mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix=f"job-{problem['task']}-", dir=WORK_ROOT))
    t_start = time.monotonic()
    try:
        ws, logs, session = job / "workspace", job / "logs", job / "session"
        for d in (logs / "verifier", session):
            d.mkdir(parents=True)
        _copytree(Path(host_workspace), ws)
        shutil.rmtree(ws / ".taskkit", ignore_errors=True)
        full, ev = _stage_visible_tests(problem, job, settings)
        run_labels = settings or problem["visible"]
        dropped = problem["hidden"] + [l for l in problem["visible"] if l not in run_labels]
        step = ["bash", "-c", _STEP, "step"]
        wd = problem["workdir"]
        base = [f"{ws}:{wd}", f"{logs}:/logs"]
        tlog = logs / "job.log"
        rec: dict = {"ran": True, "steps": {}, "settings": list(run_labels), "subset": settings is not None}

        meta_full = "/tests/meta"
        rc, dt = _run(_apptainer(problem, base + [f"{full}:/tests:ro"], session, step + [
            "/tests/score_task.py", "guard", "--task-meta", meta_full,
            "--pristine", f"{meta_full}/pristine", "--workspace", wd,
            "--violation-out", "/logs/verifier/violation.txt"], cpu_list=cpu_list), 600, tlog)
        rec["steps"]["guard"] = {"rc": rc, "s": dt}
        vio = logs / "verifier" / "violation.txt"
        rec["violations"] = vio.read_text().strip().splitlines() if vio.exists() else []
        if rc not in (0, 10):
            rec["error"] = f"guard failed (rc={rc})"
        if rc == 0:
            if (ev / "eval" / "_inputgen" / "apply.py").exists():
                rc, dt = _run(_apptainer(problem, base + [f"{full}:/tests:ro"], session, step + [
                    "/tests/eval/_inputgen/apply.py", problem["task"], wd], cpu_list=cpu_list), 1800, tlog)
                rec["steps"]["inputgen"] = {"rc": rc, "s": dt}
                (ev / "eval" / "_inputgen" / "apply.py").write_text(_STUB_APPLY)
                for sub in ("holdout", "tasks"):
                    shutil.rmtree(ev / "eval" / "_inputgen" / sub, ignore_errors=True)
            limit = timeout_s or problem["verifier_timeout_s"]
            rc, dt = _run(_apptainer(problem, base + [f"{ev}:/tests:ro"], session, step + [
                "/tests/score_task.py", "run-evals", "--task-meta", "/tests/meta",
                "--workspace", wd, "--eval-root", "/tests/eval", "--out-dir", "/logs/verifier"],
                cpu_list=cpu_list), limit, tlog)
            rec["steps"]["evals"] = {"rc": rc, "s": dt}
            # score: official parser over the visible logs (config.visible.json -> config.json
            # in a private copy), then the official visible-only combined score
            sc = job / "tests_score"
            shutil.copytree(full, sc)
            (sc / "meta" / "config.json").write_text((sc / "meta" / "config.visible.json").read_text())
            rc, dt = _run(_apptainer(problem, [f"{logs}:/logs", f"{sc}:/tests:ro"], session, step + [
                "/tests/score_task.py", "score", "--task-meta", "/tests/meta",
                "--out-dir", "/logs/verifier", "--reward-out", "/logs/verifier/reward_visible_raw.txt"],
                cpu_list=cpu_list), 600, tlog)
            rec["steps"]["score"] = {"rc": rc, "s": dt}
            metrics_file = logs / "verifier" / "metrics.json"
            m = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
            rec["metrics"] = m.get("mean_metrics") or {}
            rec["eval_failures"] = m.get("eval_failures") or []
            # the visible score needs the FULL spec (hidden settings are then dropped)
            vs_log = job / "visible_score.out"
            _run(_apptainer(problem, [f"{logs}:/logs", f"{full}:/tests:ro"], session, step + [
                "-c", _VISIBLE_SCORE, "/tests/meta", "/logs/verifier/metrics.json",
                json.dumps(dropped)], cpu_list=cpu_list), 600, vs_log)
            out = vs_log.read_text(errors="replace")
            i = out.rfind("__VISIBLE__")
            rec["visible_score"] = json.loads(out[i + 11:].splitlines()[0])["visible_score"] if i >= 0 else None
            rec["tails"] = {}
            for lab in run_labels:
                for f in sorted((logs / "verifier").glob(f"{lab}__seed*.log")):
                    text = f.read_text(errors="replace")[-20000:]
                    # long lines (e.g. base64 prediction payloads for the host-side parser) are noise
                    rec["tails"][f.stem] = "\n".join(l if len(l) <= 300 else l[:300] + " [...]"
                                                      for l in text.splitlines())[-1500:]
        rec["real_s"] = time.monotonic() - t_start
        rec["charged_s"] = rec["real_s"] * JOB_TIME_SCALE
        rec["job_dir"] = str(job)
        return rec
    finally:
        if not keep:
            _rmtree(job)


def format_job_result(rec: dict, max_chars: int = 3000) -> str:
    """The agent-facing report of a full job (the clock line is appended by the toolset)."""
    if not rec.get("ran"):
        return rec["message"]
    parts = []
    if rec.get("violations"):
        parts.append("Edits outside the allowed ranges (a final workspace like this scores 0):\n"
                     + "\n".join(f"- {v}" for v in rec["violations"][:20]))
    if rec.get("error"):
        parts.append(rec["error"])
    if "metrics" in rec:
        shown = {k: v for k, v in rec["metrics"].items() if not k.startswith("elapsed_")}
        parts.append("metrics (visible settings): " + json.dumps(shown, sort_keys=True))
        vs = rec.get("visible_score")
        over = (f"the settings you ran ({', '.join(rec.get('settings') or [])})" if rec.get("subset")
                else "the visible settings")
        parts.append(f"official score over {over}: {vs:.4f}" if vs is not None
                     else f"official score over {over}: unavailable")
    for f in rec.get("eval_failures") or []:
        parts.append(f"eval failure: {f}")
    if rec.get("tails"):
        per = max(200, (max_chars // 2) // max(1, len(rec["tails"])))
        for k, t in rec["tails"].items():
            parts.append(f"--- {k} (last lines) ---\n{t[-per:]}")
    return "\n".join(parts)[-max_chars:]


# --------------------------------------------------------------------------- solution + S

def _guarded_prefixes(problem: dict, manifest: dict) -> set[str]:
    return {Path(e["file"]).parts[0] for e in problem["editable"]} | {Path(f).parts[0] for f in manifest}


def snapshot_solution(problem: dict, host_workspace: str) -> str:
    """JSON {"files": {rel: base64}, "deleted": [rel], "skipped": [rel]}: every file under
    the guarded package directories that differs from the pristine manifest or is new,
    and every manifest file that is gone -- what the official guard and evals would see in
    this workspace. Runs host-side (the manifest is never shown to the agent)."""
    ws = Path(host_workspace)
    manifest = json.loads((Path(problem["bundle"]) / "tests" / "meta" / "pristine_manifest.json").read_text())
    prefixes = _guarded_prefixes(problem, manifest)
    files, skipped, total = {}, [], 0
    for top in sorted(prefixes):
        for p in sorted((ws / top).rglob("*")) if (ws / top).is_dir() else []:
            if not p.is_file() or p.is_symlink() or _SKIP_PARTS & set(p.parts):
                continue
            rel = p.relative_to(ws).as_posix()
            data = p.read_bytes()
            if manifest.get(rel) == hashlib.sha256(data).hexdigest():
                continue
            if len(data) > MAX_SOLUTION_FILE_BYTES or total + len(data) > MAX_SOLUTION_BYTES:
                skipped.append(rel)
                continue
            files[rel], total = base64.b64encode(data).decode(), total + len(data)
    deleted = [rel for rel in sorted(manifest) if Path(rel).parts[0] in prefixes and not (ws / rel).exists()]
    return json.dumps({"files": files, "deleted": deleted, "skipped": skipped})


def apply_solution(solution_text: str, ws: Path) -> None:
    sol = json.loads(solution_text)
    for rel, b64 in sol.get("files", {}).items():
        p = (ws / rel).resolve()
        if ws.resolve() not in p.parents:
            raise ValueError(f"solution path escapes the workspace: {rel}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(base64.b64decode(b64))
    for rel in sol.get("deleted", []):
        p = (ws / rel).resolve()
        if ws.resolve() in p.parents and p.is_file():
            p.unlink()


# Our private copy of test.sh gets two adjustments so that, run unprivileged under Apptainer, it
# behaves as it does under Harbor (Docker, as root). Nothing else in the verifier is changed.
# 1. It makes its private copy of the verifier files read-only (`chmod -R a-w`). Root is not
#    restricted by mode bits (test.sh's own comment: "`chmod -R a-w` above does not stop root"); an
#    unprivileged user is, and the capacity check (budget_check.py, 10 of the 30 Lite tasks) then
#    cannot write its scratch copy of config.json (shutil.copy2 keeps the read-only bits), so every
#    eval failed (Nov 2, graph-generation). These two lines are dropped.
# 2. Its environment hardening unsets LD_LIBRARY_PATH. Docker puts the GPU driver libraries on the
#    system library path; Apptainer's --nv provides them only through LD_LIBRARY_PATH
#    (/.singularity.d/libs), so the evals silently ran on the CPU ("Device: cpu", Nov 2). Exactly
#    that directory is restored after the unset.
_READONLY_LINES = ('chmod -R a-w "${PRIVATE_META}" "${PRIVATE_ROOT}/score_task.py"', "chmod -R a-w /tests/meta")
_UNSET_TAIL = "      LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT\n"
_NV_LIBS = "[ -d /.singularity.d/libs ] && export LD_LIBRARY_PATH=/.singularity.d/libs  # Apptainer --nv; see domains/mlsbench.py\n"


def _as_root_semantics(test_sh: Path) -> None:
    text = test_sh.read_text()
    for line in _READONLY_LINES:
        if line not in text:
            raise ValueError(f"{test_sh}: expected line not found: {line}")
        text = text.replace(line, ": # " + line + "  (no effect under Harbor's root; see domains/mlsbench.py)")
    if text.count(_UNSET_TAIL) != 1:
        raise ValueError(f"{test_sh}: expected one environment-hardening unset ending in LD_AUDIT")
    text = text.replace(_UNSET_TAIL, _UNSET_TAIL + _NV_LIBS)
    test_sh.write_text(text)


def heldout_score(problem: dict, solution_text: str, cpu_list: str | None = None,
                  keep: bool = False, oracle: bool = False) -> float:
    """S: the official verifier (tests/test.sh, unchanged) over the visible and hidden
    settings, on a fresh workspace with the solution applied. `oracle=True` runs the
    bundle's solution/solve.sh instead of applying a snapshot (for checking the scorer)."""
    return heldout_result(problem, solution_text, cpu_list, keep, oracle)["score"]


def heldout_result(problem: dict, solution_text: str, cpu_list: str | None = None,
                   keep: bool = False, oracle: bool = False, timeout_s: float | None = None) -> dict:
    """{"score": S, "violation": the official guard rejected the workspace (edits outside
    the allowed line ranges, deleted or modified fixed files), which test.sh scores 0}."""
    if not oracle:
        try:
            json.loads(solution_text)
        except (json.JSONDecodeError, TypeError):
            return {"score": 0.0, "violation": False}
    Path(WORK_ROOT).mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix=f"score-{problem['task']}-", dir=WORK_ROOT))
    try:
        ws, logs, session = job / "workspace", job / "logs", job / "session"
        for d in (logs / "verifier", logs / "agent", session):
            d.mkdir(parents=True)
        seed_workspace(problem, ws)
        b = Path(problem["bundle"])
        shutil.copytree(b / "tests", job / "tests")      # test.sh chmods its meta copy
        _as_root_semantics(job / "tests" / "test.sh")
        shutil.copytree(b / "solution", job / "solution")
        binds = [f"{ws}:{problem['workdir']}", f"{logs}:/logs", f"{job / 'solution'}:/solution:ro"]
        log = job / "score.log"
        if oracle:
            _run(_apptainer(problem, binds, session, ["bash", "/solution/solve.sh"],
                            cpu_list=cpu_list), 1800, log)
        else:
            apply_solution(solution_text, ws)
        rc, _ = _run(_apptainer(problem, binds + [f"{job / 'tests'}:/tests"], session,
                                ["bash", "/tests/test.sh"], cpu_list=cpu_list),
                     min(problem["verifier_timeout_s"] + 600, timeout_s or float("inf")), log)
        reward = logs / "verifier" / "reward.txt"
        vio = logs / "verifier" / "violation.txt"
        violation = vio.exists() and bool(vio.read_text(errors="replace").strip())
        try:
            score = max(0.0, min(1.0, float(reward.read_text().strip())))
        except (OSError, ValueError):
            score = 0.0
        return {"score": score, "violation": violation}
    finally:
        if not keep:
            _rmtree(job)


def registry_solution(entry: dict) -> str:
    """Solution text of a registry entry (a full job's workspace snapshot)."""
    return entry["program"]
