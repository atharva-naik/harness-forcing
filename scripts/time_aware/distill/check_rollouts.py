"""Acceptance checks for data-A rollouts, Nov 24.

A rollout enters the training pool only if:
- it finished: stop condition is not harness_error, and heldout_score is present;
- it used its budget: time_used_frac >= 0.95;
- it has the forced structure: n_full_evals >= 2, n_forecasts >= 1, n_forced_reflections >= 1;
- the final workspace did not break the task's edit rules: submission_violated is 0 (when reported);
- the agent never ran pkill/killall (that can kill its own harness);
- with --max-submits K: at most K intercepted submits (a submit loop at the end of the budget is junk data);
- the task is not an MLS-Bench-Lite task (the Lite set is the evaluation set).
Exploits that read hidden answers or the simulator's true state cannot be checked automatically; add those rollout ids
to --exclude after reading them.

    python check_rollouts.py --rollouts /tmp/mar_rl/mlsbench/runs/dataA_v5d_r{1,2,3} --out <dir>/check_rollouts.json \
        [--exclude <rollout_id> ...]
Writes the JSON (accepted ids, a row per rollout with every metric) and prints a table. Works for MLS-Bench plan
outputs alike.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segments as sg  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "environments" / "time_aware"))

KEEP = ["heldout_score", "official_score", "time_used_frac", "n_full_evals", "n_forecasts", "n_forced_forecasts",
        "n_resampled_forecasts", "n_forced_reflections", "n_flushes", "n_forced_flushes", "n_judge_calls",
        "n_judge_plateaued", "n_discarded_calls", "n_submit_intercepted", "n_duplicate_evals_refused",
        "n_text_continues", "submission_violated"]
KILL = re.compile(r"\b(?:pkill|killall)\b")


def lite_tasks() -> set[str]:
    try:
        from time_aware.domains import mlsbench as mb
        return set(mb.LITE)
    except Exception:  # the environment package is not importable here: read the tuple from the source
        src = (ROOT / "environments/time_aware/time_aware/domains/mlsbench.py").read_text()
        body = src[src.index("LITE = ("):]
        return set(re.findall(r'"([a-z0-9-]+)"', body[:body.index(")")]))


def commands(trace: dict) -> list[str]:
    out = []
    for n in trace.get("nodes") or []:
        for c in (n.get("message") or {}).get("tool_calls") or []:
            out.append(str(sg.call_args(c).get("command", "")))
    return out


def check(row: dict, lite: set[str], min_time_used: float = 0.95, min_full_evals: int = 2,
          max_submits: int | None = None) -> dict:
    t = row["trace"]
    m = t.get("metrics") or {}
    r = {"rollout_id": row["rollout_id"], "task": row["task"], "stop": t.get("stop_condition")}
    r.update({k: m.get(k) for k in KEEP})
    why = []
    if row["task"] in lite:
        why.append("Lite task")
    if t.get("stop_condition") == "harness_error" or m.get("heldout_score") is None:
        why.append(f"not finished ({t.get('stop_condition')})")
    if (m.get("time_used_frac") or 0) < min_time_used:
        why.append(f"time used {m.get('time_used_frac')}")
    if (m.get("n_full_evals") or 0) < min_full_evals:
        why.append(f"{m.get('n_full_evals')} full evals")
    if (m.get("n_forecasts") or 0) < 1:
        why.append("no forecast")
    if (m.get("n_forced_reflections") or 0) < 1:
        why.append("no forced reflection")
    if max_submits is not None and (m.get("n_submit_intercepted") or 0) > max_submits:
        why.append(f"submit loop ({int(m.get('n_submit_intercepted'))} intercepted submits)")
    if m.get("submission_violated"):
        why.append("final workspace broke the edit rules")
    if any(KILL.search(c) for c in commands(t)):
        why.append("pkill/killall in the agent's commands")
    r["n_segments"] = len(sg.segments_of(row))
    r["reasons"] = why
    r["accepted"] = not why
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="rollout ids excluded by hand (exploits, section 4.6)")
    ap.add_argument("--min-time-used", type=float, default=0.95)
    ap.add_argument("--min-full-evals", type=int, default=2)
    ap.add_argument("--max-submits", type=int, default=None, help="reject rollouts with more intercepted submits")
    a = ap.parse_args()
    lite = lite_tasks()
    rows = [check(r, lite, a.min_time_used, a.min_full_evals, a.max_submits) for r in sg.load_rollouts(a.rollouts)]
    for r in rows:
        if r["rollout_id"] in a.exclude:
            r["accepted"], r["reasons"] = False, r["reasons"] + ["excluded by hand"]
    acc = [r["rollout_id"] for r in rows if r["accepted"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"accepted": acc, "rows": rows}, indent=1))
    cols = ["task", "heldout_score", "time_used_frac", "n_full_evals", "n_forecasts", "n_forced_reflections",
            "n_flushes", "n_judge_plateaued", "n_segments"]
    print(" | ".join(cols + ["accepted", "reasons"]))
    for r in sorted(rows, key=lambda r: r["rollout_id"]):
        f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
        print(" | ".join([f(r.get(c)) for c in cols] + [str(r["accepted"]), "; ".join(r["reasons"])]))
    print(f"\n{len(acc)} of {len(rows)} rollouts accepted; {sum(r['n_segments'] for r in rows if r['accepted'])} segments")


if __name__ == "__main__":
    main()
