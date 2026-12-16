"""Per-rollout memory cap for Chalk sandboxes, enforced from user space.

Chalk's gVisor sandboxes have no cgroups, so Apptainer cannot limit a rollout container's
memory (`--memory`), and the only enforced limit is the whole sandbox's: one runaway agent
script (e.g. a brute-force search with a multiprocessing pool sized from the 128+ visible
CPUs, each worker under its own 4 GB RLIMIT_AS) OOM-killed whole training sandboxes on Oct 27
and 28. This watchdog stands in for a per-container cgroup limit (decided with the user on
2026-10-28, option (a): kill the offending command, the rollout continues):

- Every INTERVAL seconds it groups processes by mount namespace. Each rollout's Apptainer
  instance, and every command exec'd into it, shares one mount namespace; the training stack
  (trainer, vLLM, orchestrator) lives in the sandbox's own namespace and is never touched.
- If one rollout's resident memory exceeds CAP, it SIGKILLs that rollout's largest process
  and its descendants, repeatedly, until the rollout is under CAP. Protected inside a rollout:
  the agent's harness program, the container's init processes, and the run_job runner (so the
  job reports a failure instead of vanishing). The agent sees its command or job die, as if it
  ran out of memory, and carries on.
- If the whole sandbox has less than MIN_FREE of its memory available, it does the same to
  the rollout using the most memory, until enough is free.

Every kill is logged (one JSON line each) to LOG, with a periodic summary line.

    python rollout_mem_watch.py [--cap-gb 8] [--min-free 0.15] [--interval 5] [--log PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time

PROTECTED_COMM = {"appinit", "starter", "starter-suid", "sinit", "squashfuse", "squashfuse_ll",
                  "fuse-overlayfs", "tini"}
PROTECTED_CMDLINE = ("vf-scripts/",       # the agent's harness program (verifiers bash harness)
                     "TA_JOB_RUNNER_v1")  # the run_job runner; its child (the job) may be killed


def _read(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="replace")
    except OSError:
        return None


def snapshot() -> dict[int, dict]:
    procs = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        status = _read(f"/proc/{pid}/status")
        if not status:
            continue
        info = {"pid": pid, "rss_kb": 0, "ppid": 0, "comm": "", "threads": 1}
        for line in status.splitlines():
            k, _, v = line.partition(":")
            if k == "VmRSS":
                info["rss_kb"] = int(v.split()[0])
            elif k == "PPid":
                info["ppid"] = int(v.strip())
            elif k == "Threads":
                info["threads"] = int(v.strip())
            elif k == "Name":
                info["comm"] = v.strip()
            elif k == "State" and v.strip().startswith("Z"):
                info["zombie"] = True
        try:
            info["ns"] = os.readlink(f"/proc/{pid}/ns/mnt")
        except OSError:
            continue
        info["cmdline"] = (_read(f"/proc/{pid}/cmdline") or "").replace("\0", " ")
        procs[pid] = info
    return procs


def protected(p: dict) -> bool:
    return p["comm"] in PROTECTED_COMM or any(s in p["cmdline"] for s in PROTECTED_CMDLINE)


def descendants(procs: dict[int, dict], root: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for p in procs.values():
        kids.setdefault(p["ppid"], []).append(p["pid"])
    out, stack = [], [root]
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(kids.get(pid, []))
    return out


def mem_available_frac() -> float:
    info = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        if v.strip():
            info[k] = int(v.split()[0])
    total = info.get("MemTotal", 1)
    return info.get("MemAvailable", total) / total


def kill_largest(procs: dict[int, dict], members: list[dict], reason: str, log) -> int:
    """Kill the largest killable process of a rollout and its descendants; return KB freed."""
    cands = sorted((p for p in members if not protected(p) and not p.get("zombie")),
                   key=lambda p: -p["rss_kb"])
    if not cands:
        return 0
    top = cands[0]
    tree = [pid for pid in descendants(procs, top["pid"])
            if pid in procs and procs[pid]["ns"] == top["ns"] and not protected(procs[pid])]
    freed = sum(procs[pid]["rss_kb"] for pid in tree)
    for pid in tree:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    log({"event": "kill", "reason": reason, "ns": top["ns"], "pid": top["pid"],
         "comm": top["comm"], "cmd": top["cmdline"][:200], "tree": len(tree),
         "freed_mb": round(freed / 1024)})
    return freed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-gb", type=float, default=8.0)
    ap.add_argument("--min-free", type=float, default=0.15)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--log", default=os.path.join(os.environ.get("MAR_SCRATCH", "/tmp/mar_rl"),
                                                  "runs", "rollout_mem_watch.log"))
    a = ap.parse_args()
    cap_kb = int(a.cap_gb * 1024 * 1024)
    host_ns = os.readlink("/proc/1/ns/mnt")
    own_ns = os.readlink("/proc/self/ns/mnt")

    def log(rec: dict) -> None:
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")

    log({"event": "start", "cap_gb": a.cap_gb, "min_free": a.min_free, "host_ns": host_ns})
    last_summary = 0.0
    while True:
        procs = snapshot()
        rollouts: dict[str, list[dict]] = {}
        for p in procs.values():
            if p["ns"] not in (host_ns, own_ns):
                rollouts.setdefault(p["ns"], []).append(p)
        totals = {ns: sum(p["rss_kb"] for p in ps) for ns, ps in rollouts.items()}
        for ns, total in totals.items():
            while total > cap_kb:
                freed = kill_largest(procs, rollouts[ns], f"rollout over {a.cap_gb:g} GB "
                                     f"({total // 1024} MB)", log)
                if not freed:
                    break
                total -= freed
                rollouts[ns] = [p for p in rollouts[ns] if p["pid"] in snapshot()]
        tries = 0
        while mem_available_frac() < a.min_free and rollouts and tries < 20:
            ns = max(rollouts, key=lambda n: sum(p["rss_kb"] for p in rollouts[n]))
            if not kill_largest(procs, rollouts[ns], f"sandbox below {a.min_free:.0%} free", log):
                break
            time.sleep(1)
            procs = snapshot()
            rollouts = {}
            for p in procs.values():
                if p["ns"] not in (host_ns, own_ns):
                    rollouts.setdefault(p["ns"], []).append(p)
            tries += 1
        if time.time() - last_summary > 60:
            last_summary = time.time()
            top = sorted(totals.values(), reverse=True)[:3]
            # total threads/tasks: Chalk enforces a per-sandbox thread limit; unexplained SIGKILLs
            # (router, PID 1) on Oct 28-29 may be that limit being hit
            log({"event": "summary", "rollouts": len(totals), "top_mb": [t // 1024 for t in top],
                 "mem_available": round(mem_available_frac(), 3), "processes": len(procs),
                 "threads": sum(p["threads"] for p in procs.values()),
                 "zombies": sum(1 for p in procs.values() if p.get("zombie"))})
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
