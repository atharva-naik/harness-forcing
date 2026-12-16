"""Score each task's oracle (solution/solve.sh, the strongest baseline) and its untouched scaffold
with the official verifier, in parallel, to check the scorer on a new machine against the
leaderboard (and babel's Oct 25 numbers in docs/time_aware/MLSBENCH.md section 5).

    python scripts/time_aware/mlsbench/oracle_check.py <out.json> <task> [<task> ...]
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor

from time_aware.domains import mlsbench as mb


def one(task: str, oracle: bool) -> dict:
    p = mb.load_problem(task)
    t0 = time.time()
    s = mb.heldout_score(p, "" if oracle else json.dumps({"files": {}, "deleted": []}), oracle=oracle)
    return {"task": task, "which": "oracle" if oracle else "scaffold", "S": s, "wall_s": round(time.time() - t0)}


if __name__ == "__main__":
    out, tasks = sys.argv[1], sys.argv[2:]
    jobs = [(t, o) for t in tasks for o in (True, False)]
    with ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(lambda a: one(*a), jobs))
    json.dump(res, open(out, "w"), indent=1)
    for r in res:
        print(r)
