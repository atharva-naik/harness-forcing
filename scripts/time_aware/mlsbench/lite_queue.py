"""Run every MLS-Bench-Lite task once against an already running model server, packing tasks
onto free GPUs: each task is its own eval (chalk_eval_gpu.sh with one `<task>=<gpu ids>` slot), and
a task starts as soon as enough GPUs (and declared memory) are free. Restartable: tasks with a
finished result are skipped, a task whose eval died is moved to <out>/_incomplete/ and rerun.

Replaces the hand-made per-phase queues of Nov 2-4 (one phase per GPU size, each waiting for the
slowest task). Order: most GPUs first (so the 3- and 4-GPU tasks are not starved by backfill), then
the longest verifier timeout (final scoring is the slow part), then the Lite order.

    source scripts/time_aware/mlsbench/mlsbench_env.sh   # (lite_sweep.sh does this)
    PYTHONPATH=environments/time_aware python scripts/time_aware/mlsbench/lite_queue.py \
        --label base-qwen35-9b-think --out $MAR_SCRATCH/mlsbench/runs/lite_9b_5h \
        --server-url http://localhost:8000 --gpus 1,2,3,4,5,6,7

Writes <out>/queue.log (one line per start/end) and <out>/queue_state.json (PIDs, GPUs, times,
return codes); its own PID goes in <out>/QUEUE_PID. Stop it, and the evals it started, by those
PIDs (each eval runs in its own session: kill -- -<pid>).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from time_aware.domains import mlsbench as mb

REPO = Path(__file__).resolve().parents[3]
EVAL_GPU = REPO / "scripts/time_aware/mlsbench/chalk_eval_gpu.sh"


def finished(out: Path, task: str, label: str) -> bool:
    """The task's eval wrote its final metrics (the rollout and its held-out scoring are done)."""
    f = out / task / label / "monitors" / "file" / "metrics.jsonl"
    return f.is_file() and "heldout_score" in f.read_text()


def alive(pid: int | None) -> bool:
    """`pid` is still one of our evals (not a reused PID)."""
    if not pid:
        return False
    try:
        return EVAL_GPU.name in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="run name of every eval, e.g. base-qwen35-9b-think")
    ap.add_argument("--adapter", default="base", help="LoRA adapter dir, or base (grid_eval.sh)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--server-url", required=True, help="model server, without /v1")
    ap.add_argument("--gpus", required=True, help="GPU ids the tasks may use, e.g. 1,2,3,4,5,6,7")
    ap.add_argument("--tasks", default="", help="comma-separated; default: every Lite task that fits")
    ap.add_argument("--mem-gb", type=float, default=400.0,
                    help="sum of the running tasks' declared memory (task.toml memory_mb) stays under this")
    ap.add_argument("--max-running", type=int, default=12)
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true", help="print the order and GPU needs, start nothing")
    a = ap.parse_args()

    pool = [g for g in a.gpus.split(",") if g != ""]
    names = [t for t in a.tasks.split(",") if t] or list(mb.LITE)
    probs = {t: mb.load_problem(t) for t in names}
    skip = [t for t in names if (probs[t]["gpus"] or 0) > len(pool)]
    todo = [t for t in names if t not in skip]
    todo.sort(key=lambda t: (-(probs[t]["gpus"] or 0), -probs[t]["verifier_timeout_s"], mb.LITE.index(t)
                             if t in mb.LITE else 99))
    for t in skip:
        print(f"skip {t}: needs {probs[t]['gpus']} GPUs, the pool has {len(pool)}")
    if a.dry_run:
        for t in todo:
            p = probs[t]
            print(f"{t:42s} gpus {p['gpus'] or 0}  mem {p['memory_mb'] / 1024:.0f} GB  "
                  f"verifier timeout {p['verifier_timeout_s'] / 3600:.1f} h  "
                  f"{'done' if finished(a.out, t, a.label) else ''}")
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    pid_file, state_file, log_file = a.out / "QUEUE_PID", a.out / "queue_state.json", a.out / "queue.log"
    if pid_file.exists():
        try:
            other = int(pid_file.read_text())
            if other != os.getpid() and Path(f"/proc/{other}/cmdline").read_bytes().find(b"lite_queue.py") >= 0:
                print(f"another queue (PID {other}) runs on {a.out}; stop it first")
                return 1
        except (OSError, ValueError):
            pass
    pid_file.write_text(str(os.getpid()))
    state = json.loads(state_file.read_text()) if state_file.exists() else {}

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with log_file.open("a") as f:
            f.write(line + "\n")

    def save() -> None:
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_file)

    running: dict[str, tuple[subprocess.Popen | None, list[str]]] = {}
    # a previous queue's evals that are still running keep their GPUs (this queue only waits for them)
    for t, s in state.items():
        if s.get("end") is None and alive(s.get("pid")):
            running[t] = (None, s["gpus"])
            log(f"adopt {t} (PID {s['pid']}, GPUs {','.join(s['gpus']) or '-'})")
    pending = []
    for t in todo:
        if finished(a.out, t, a.label):
            continue
        if t in running:
            continue
        if (a.out / t).exists():  # an eval that died: keep its output aside, start fresh
            dest = a.out / "_incomplete" / f"{t}.{time.strftime('%Y%m%dT%H%M%S')}"
            dest.parent.mkdir(exist_ok=True)
            shutil.move(str(a.out / t), dest)
            log(f"moved the unfinished {t} to {dest}")
        pending.append(t)
    log(f"queue: {len(pending)} to run, {len(running)} running, GPUs {','.join(pool)}, "
        f"budget scale {os.environ.get('MLSBENCH_BUDGET_SCALE', '?')}")

    env = dict(os.environ, MLSBENCH_SERVER_URL=a.server_url, MLSBENCH_NO_MEMWATCH="1")
    while pending or running:
        for t in list(running):
            proc, gpus = running[t]
            rc = proc.poll() if proc else (None if alive(state[t]["pid"]) else -1)
            if rc is None:
                continue
            del running[t]
            state[t].update(end=time.time(), rc=rc, finished=finished(a.out, t, a.label))
            save()
            log(f"end {t} rc={rc} finished={state[t]['finished']} after "
                f"{(state[t]['end'] - state[t]['start']) / 3600:.2f} h")
        busy = {g for _, gs in running.values() for g in gs}
        free = [g for g in pool if g not in busy]
        mem = sum(probs[t]["memory_mb"] or 0 for t in running) / 1024
        for t in list(pending):
            need = probs[t]["gpus"] or 0
            over_mem = running and mem + (probs[t]["memory_mb"] or 0) / 1024 > a.mem_gb  # alone, a task always fits
            if len(running) >= a.max_running or need > len(free) or over_mem:
                continue
            gpus, free = free[:need], free[need:]
            mem += (probs[t]["memory_mb"] or 0) / 1024
            with (a.out / f"{t}.queue.log").open("a") as f:
                proc = subprocess.Popen(["bash", str(EVAL_GPU), a.label, a.adapter, str(a.out), f"{t}={','.join(gpus)}"],
                                        cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            running[t] = (proc, gpus)
            pending.remove(t)
            state[t] = {"pid": proc.pid, "gpus": gpus, "start": time.time(), "end": None, "rc": None}
            save()
            log(f"start {t} on GPUs {','.join(gpus) or '-'} (PID {proc.pid})")
        if pending or running:
            time.sleep(a.poll)
    done = [t for t in todo if finished(a.out, t, a.label)]
    log(f"queue done: {len(done)}/{len(todo)} finished; not finished: {[t for t in todo if t not in done]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
