"""Start each task's oracle (solution/solve.sh) through the official verifier with the job dir kept,
to read the first minutes of its eval logs (an infra failure shows within minutes, a working eval
keeps training). Prints the job dir per task; kill the process by PID once the logs are read.

    python scripts/time_aware/mlsbench/oracle_probe.py <task>=<gpu> ...
"""
import os, subprocess, sys, threading

from time_aware.domains import mlsbench as mb


def one(task: str, gpu: str) -> None:
    os.environ["APPTAINERENV_CUDA_VISIBLE_DEVICES"] = gpu   # process-wide; threads share it, so run one task per process
    p = mb.load_problem(task)
    t = float(os.environ.get("PROBE_TIMEOUT", 0)) or None   # cut the verifier off (whole session)
    print(task, mb.heldout_result(p, "", keep=True, oracle=True, timeout_s=t), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2:   # one child process per task, each with its own GPU
        procs = [subprocess.Popen([sys.executable, __file__, a]) for a in sys.argv[1:]]
        [p.wait() for p in procs]
    else:
        task, gpu = sys.argv[1].split("=")
        one(task, gpu)
