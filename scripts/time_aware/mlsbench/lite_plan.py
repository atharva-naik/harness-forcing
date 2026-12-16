"""Run several MLS-Bench-Lite sweep arms at once in one sandbox: one scheduler for every (arm, task)
job, a shared pool of task GPUs, and the model servers the arms need, started and stopped as the
jobs require. Restartable: rerun the same command after a crash or preemption; finished jobs are
skipped, running evals and healthy servers are adopted, and a job whose eval died is moved aside and
rerun.

    source scripts/time_aware/mlsbench/mlsbench_env.sh
    PYTHONPATH=environments/time_aware python scripts/time_aware/mlsbench/lite_plan.py <plan.json>
        [--dry-run]

The plan (see scripts/time_aware/mlsbench/plans/):

    {"state_dir": "...",            # queue log, state, server logs (one per sandbox)
     "task_gpus": "2,3,4,5",        # GPUs for task jobs; servers use their own
     "mem_gb": 600,                 # running jobs' declared memory (task.toml) stays under this
     "servers": {"4b": {"model": "Qwen/Qwen3.5-4B", "lora": 1, "tp": 1, "gpus": "0", "port": 8000}, ...},
     "arms": [{"name": "4b-1h", "server": "4b", "label": "base-qwen35-4b-think-1h",
               "out": ".../runs/lite_4b_1h_p", "budget_scale": 0.2,
               "config": "eval_mlsbench_lite.toml"}, ...],     # config: optional (default shown)
     "tasks": ["ml-clustering-algorithm", ...]}

Scheduling (the GPU "pyramid" of Nov 2-4, done jointly over arms): jobs in order of estimated
GPU-hours, largest first, with EASY backfilling: when the first job that does not fit is waiting for
GPUs, a later job may start only if it would not delay it (it ends, by its estimate, before enough
GPUs free up, or it uses GPUs the waiting job will not need). Estimates (lite_task_hours.json):
rollout = budget x the 4B's time used at 5 h (at least 30% of the budget for other models), plus
the baselines' full-evaluation time for the final scoring. They only order the jobs.

Servers: an arm's jobs start only while its server is healthy. A server starts when its arms have
jobs left and its GPUs are free of other servers; it stops once none of its arms' jobs is pending
or still in its agent phase, so a server that shares GPUs with another (the 27B on the 4B's and
9B's GPUs) starts while the others' final scoring is still running. A job's agent phase ends when
its final scoring starts: a process under it runs tests/test.sh (the eval only logs "rollout done"
after scoring).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from time_aware.domains import mlsbench as mb

REPO = Path(__file__).resolve().parents[3]
HERE = REPO / "scripts/time_aware/mlsbench"
EVAL_GPU = HERE / "chalk_eval_gpu.sh"
SERVE = HERE / "chalk_serve.sh"
HOURS = json.loads((HERE / "lite_task_hours.json").read_text())


def now() -> float:
    return time.time()


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return ""


def children_map() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    return kids


def scoring_started(pid: int, kids: dict[int, list[int]]) -> bool:
    """A process under `pid` runs the official verifier (tests/test.sh), which only the final
    held-out scoring runs (the visible jobs run score_task.py's steps directly): the agent is done."""
    stack = list(kids.get(pid, []))
    while stack:
        p = stack.pop()
        if "/tests/test.sh" in cmdline(p):
            return True
        stack.extend(kids.get(p, []))
    return False


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


class Job:
    def __init__(self, arm: dict, task: str, problem: dict):
        self.arm, self.task, self.p = arm, task, problem
        self.key = f"{arm['name']}/{task}"
        self.gpus_needed = problem["gpus"] or 0
        h = HOURS.get(task, {})
        frac = h.get("time_used_frac_4b_5h")
        frac = 0.3 if frac is None else frac
        if arm["server_model"] != "Qwen/Qwen3.5-4B":
            frac = max(frac, 0.3)
        budget_h = problem["agent_timeout_s"] * arm["budget_scale"] / 3600
        self.rollout_h = budget_h * frac + 0.1
        self.est_h = self.rollout_h + (h.get("scoring_h") or 1.0) + 0.2
        self.weight = max(self.gpus_needed, 0.25) * self.est_h

    @property
    def dir(self) -> Path:
        return Path(self.arm["out"]) / self.task

    def finished(self) -> bool:
        f = self.dir / self.arm["label"] / "monitors" / "file" / "metrics.jsonl"
        return f.is_file() and "heldout_score" in f.read_text()

    def rollout_done(self) -> bool:
        for f in (self.dir / self.arm["label"] / "logs").glob("attempt_*/envs/eval/*.log"):
            try:
                if "rollout done" in f.read_text(errors="replace"):
                    return True
            except OSError:
                pass
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--poll", type=float, default=30.0)
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text())
    sd = Path(plan["state_dir"])
    pool = [g for g in plan["task_gpus"].split(",") if g]
    servers = plan["servers"]
    for arm in plan["arms"]:
        arm["server_model"] = servers[arm["server"]]["model"]
    probs = {t: mb.load_problem(t) for t in plan["tasks"]}
    # an arm may list its own tasks (a subset of the plan's), e.g. to rerun a lost sandbox's leftovers
    jobs = [Job(arm, t, probs[t]) for arm in plan["arms"] for t in arm.get("tasks", plan["tasks"])]
    too_big = [j for j in jobs if j.gpus_needed > len(pool)]
    jobs = sorted((j for j in jobs if j not in too_big), key=lambda j: -j.weight)
    if a.dry_run:
        for j in too_big:
            print(f"skip {j.key}: needs {j.gpus_needed} GPUs, the pool has {len(pool)}")
        for j in jobs:
            print(f"{j.key:52s} gpus {j.gpus_needed}  est {j.est_h:5.1f} h  weight {j.weight:6.1f}"
                  f"{'  done' if j.finished() else ''}")
        print(f"total estimated GPU-hours {sum(j.weight for j in jobs):.0f} on {len(pool)} task GPUs")
        return 0

    sd.mkdir(parents=True, exist_ok=True)
    pid_file, state_file, log_file = sd / "PLAN_PID", sd / "plan_state.json", sd / "plan.log"
    if pid_file.exists():
        try:
            other = int(pid_file.read_text())
            if other != os.getpid() and "lite_plan.py" in cmdline(other):
                print(f"another scheduler (PID {other}) runs with {sd}; stop it first")
                return 1
        except ValueError:
            pass
    pid_file.write_text(str(os.getpid()))
    state = json.loads(state_file.read_text()) if state_file.exists() else {"jobs": {}, "servers": {}}

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with log_file.open("a") as f:
            f.write(line + "\n")

    def save() -> None:
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_file)

    # ---- servers
    srv_proc: dict[str, subprocess.Popen | None] = {}

    def srv_alive(name: str) -> bool:
        pid = state["servers"].get(name, {}).get("pid")
        c = cmdline(pid) if pid else ""
        # chalk_serve.sh execs `inference`, which renames itself PRL::Inference
        return "inference" in c.lower() or SERVE.name in c

    def srv_start(name: str) -> None:
        s = servers[name]
        out = sd / f"server_{name}"
        out.mkdir(exist_ok=True)
        env = dict(os.environ, GRID_MODEL=s["model"], GRID_TP=str(s.get("tp", 1)), GRID_LORA=str(s.get("lora", 0)),
                   SERVE_GPUS=s["gpus"], SERVE_PORT=str(s["port"]), SERVE_BACKEND_PORT=str(s["port"] + 300))
        if "gpu_mem_util" in s:   # a server on GPUs that tasks also use (cv-vae-loss)
            env["GRID_GPU_MEM_UTIL"] = str(s["gpu_mem_util"])
        if "max_num_seqs" in s:
            env["GRID_MAX_NUM_SEQS"] = str(s["max_num_seqs"])
        p = subprocess.Popen(["bash", str(SERVE), str(out)], cwd=REPO, env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.STDOUT, start_new_session=True)
        srv_proc[name] = p
        state["servers"][name] = {"pid": p.pid, "start": now(), "gpus": s["gpus"],
                                  "restarts": state["servers"].get(name, {}).get("restarts", 0)}
        save()
        log(f"server {name} ({s['model']}, TP {s.get('tp', 1)}) starting on GPUs {s['gpus']}, port {s['port']} (PID {p.pid})")

    def srv_stop(name: str) -> None:
        pid = state["servers"][name]["pid"]
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            for _ in range(30):
                if not srv_alive(name):
                    break
                time.sleep(2)
        state["servers"][name]["stop"] = now()
        save()
        log(f"server {name} stopped")

    def srv_gpus(name: str) -> set[str]:
        return set(servers[name]["gpus"].split(","))

    # ---- jobs
    running: dict[str, tuple[Job, subprocess.Popen | None]] = {}
    for j in jobs:
        s = state["jobs"].get(j.key)
        if s and s.get("end") is None and EVAL_GPU.name in cmdline(s["pid"]):
            running[j.key] = (j, None)
            log(f"adopt {j.key} (PID {s['pid']}, GPUs {','.join(s['gpus']) or '-'})")
    pending = []
    for j in jobs:
        if j.key in running or j.finished():
            continue
        if j.dir.exists():
            dest = Path(j.arm["out"]) / "_incomplete" / f"{j.task}.{time.strftime('%Y%m%dT%H%M%S')}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(j.dir), dest)
            log(f"moved the unfinished {j.key} to {dest}")
        pending.append(j)
    log(f"plan {a.plan.name}: {len(pending)} jobs to run, {len(running)} running, "
        f"{len(jobs) - len(pending) - len(running)} done; task GPUs {','.join(pool)}")

    def job_alive(key: str) -> int | None:
        j, proc = running[key]
        if proc is not None:
            return proc.poll()
        return None if EVAL_GPU.name in cmdline(state["jobs"][key]["pid"]) else -1

    while pending or running:
        # finished jobs
        for key in list(running):
            rc = job_alive(key)
            if rc is None:
                continue
            j, _ = running.pop(key)
            st = state["jobs"][key]
            st.update(end=now(), rc=rc, finished=j.finished())
            save()
            log(f"end {key} rc={rc} finished={st['finished']} after {(st['end'] - st['start']) / 3600:.2f} h")

        # a job's agent is done once its final scoring started (latched), or its rollout ended
        kids = children_map()
        for key, (j, _) in running.items():
            st = state["jobs"][key]
            if not st.get("agent_done") and (scoring_started(st["pid"], kids) or j.rollout_done()):
                st["agent_done"] = now()
                save()
                log(f"agent done {key} after {(st['agent_done'] - st['start']) / 3600:.2f} h; final scoring")

        # servers: stop the idle ones, then start the needed ones whose GPUs are free
        need = {}
        for name in servers:
            arms = {arm["name"] for arm in plan["arms"] if arm["server"] == name}
            need[name] = any(j.arm["name"] in arms for j in pending) or any(
                j.arm["name"] in arms and not state["jobs"][k].get("agent_done") for k, (j, _) in running.items())
        for name in servers:
            if srv_alive(name) and not need[name] and state["servers"][name].get("stop") is None:
                srv_stop(name)
        for name in servers:
            if need[name] and not srv_alive(name):
                if state["servers"].get(name, {}).get("stop") is None and name in state["servers"]:
                    log(f"server {name} is not running (crashed?); see {sd}/server_{name}/inference.log")
                    state["servers"][name]["stop"] = now()
                    restarts = state["servers"][name].get("restarts", 0)
                    if restarts >= 3:
                        continue
                    state["servers"][name]["restarts"] = restarts + 1
                busy = set().union(*(srv_gpus(o) for o in servers if o != name and srv_alive(o)))
                if not (srv_gpus(name) & busy):
                    srv_start(name)
        up = {name for name in servers if srv_alive(name) and healthy(servers[name]["port"])}

        # EASY backfilling over the jobs whose server is up
        busy_g = {g for key in running for g in state["jobs"][key]["gpus"]}
        free = [g for g in pool if g not in busy_g]
        mem = sum(j.p["memory_mb"] or 0 for j, _ in running.values()) / 1024
        ends = sorted((state["jobs"][k]["start"] + j.est_h * 3600, len(state["jobs"][k]["gpus"]))
                      for k, (j, _) in running.items())
        head_wait = None   # (shadow time, GPUs left over at that time) for the first job that cannot start
        for j in list(pending):
            if j.arm["server"] not in up:
                continue
            m = (j.p["memory_mb"] or 0) / 1024
            fits = j.gpus_needed <= len(free) and (not running or mem + m <= plan.get("mem_gb", 600))
            if fits and head_wait is not None:
                shadow, extra = head_wait
                if now() + j.est_h * 3600 <= shadow:
                    pass
                elif j.gpus_needed <= extra:
                    head_wait = (shadow, extra - j.gpus_needed)
                else:
                    fits = False
            if not fits:
                if head_wait is None:
                    have, shadow = len(free), now()
                    for t_end, g in ends:
                        if have >= j.gpus_needed:
                            break
                        have, shadow = have + g, max(t_end, now() + 900)
                    head_wait = (shadow, max(0, have - j.gpus_needed))
                continue
            gpus, free = free[:j.gpus_needed], free[j.gpus_needed:]
            mem += m
            s = servers[j.arm["server"]]
            env = dict(os.environ, MLSBENCH_SERVER_URL=f"http://localhost:{s['port']}", MLSBENCH_NO_MEMWATCH="1",
                       MLSBENCH_BUDGET_SCALE=str(j.arm["budget_scale"]), GRID_MODEL=s["model"],
                       GRID_LORA=str(s.get("lora", 0)), GRID_TP=str(s.get("tp", 1)),
                       GRID_BACKEND_PORT=str(s["port"] + 300),
                       MLSBENCH_THINKING="true" if j.arm.get("thinking", True) else "false",
                       GRID_CONFIG=j.arm.get("config", "eval_mlsbench_lite.toml"))  # e.g. eval_mlsbench_forcing.toml
            Path(j.arm["out"]).mkdir(parents=True, exist_ok=True)
            with (Path(j.arm["out"]) / f"{j.task}.queue.log").open("a") as f:
                proc = subprocess.Popen(["bash", str(EVAL_GPU), j.arm["label"], j.arm.get("adapter", "base"), j.arm["out"],
                                         f"{j.task}={','.join(gpus)}"], cwd=REPO, env=env, stdout=f,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            running[j.key] = (j, proc)
            pending.remove(j)
            state["jobs"][j.key] = {"pid": proc.pid, "gpus": gpus, "start": now(), "end": None, "rc": None,
                                    "est_h": round(j.est_h, 2)}
            ends = sorted(ends + [(now() + j.est_h * 3600, len(gpus))])
            save()
            log(f"start {j.key} on GPUs {','.join(gpus) or '-'} (PID {proc.pid}, est {j.est_h:.1f} h)")
        time.sleep(a.poll)

    for name in servers:
        if srv_alive(name):
            srv_stop(name)
    done = [j.key for j in jobs if j.finished()]
    log(f"plan done: {len(done)}/{len(jobs)} finished; not finished: {[j.key for j in jobs if j.key not in done]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
