"""Time-management behaviour of MLS-Bench rollouts, from their traces, Nov 24.

Separates "the model did not learn the behaviour" from "it learned it but it did not help". Per rollout:
- score: heldout_score (and official_score); time_used_frac;
- full_evals: full run_job calls that ran (scored_evals of them returned a score; the others broke the task's edit
  rules or failed); refused_evals: re-evaluations of an unchanged workspace the harness refused;
- forecast_first: share of full evaluations with a forecast call since the previous full evaluation;
- reflect_after: share of full evaluations whose next agent turn calls reflect;
- flushes, and flat_before_flush: share of flushes whose last two full evaluations before it did not beat the best
  earlier score by more than 0.005 (a restart on a real plateau);
- forecasts, reflections.
Discarded (resampled) turns are excluded. Works for plain and forced runs; for forced runs the forced calls count too,
so compare a fine-tuned model's plain-harness numbers with the forced runs' to see how much was internalised.

    python behaviour.py --rollouts /tmp/mar_rl/mlsbench/runs/<out> [...] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rewrite_harness as rh  # noqa: E402
import segments as sg  # noqa: E402

SCORE = re.compile(r"official score over (?:the visible settings|the settings you ran[^:]*):\s*(-?\d+(?:\.\d+)?)")


def events(row: dict) -> list[tuple[str, float | None]]:
    """The rollout's agent actions in order: ('forecast'|'reflect'|'flush'|'eval', score or None)."""
    out, seen = [], set()
    for seg in sg.segments_of(row):
        msgs = seg["messages"]
        for k, m in enumerate(msgs):
            if m.get("role") != "assistant" or seg["node_ids"][k] in seen:   # segments may share a prefix
                continue
            seen.add(seg["node_ids"][k])
            for c in m.get("tool_calls") or []:
                name = sg.call_name(c)
                if name in ("forecast", "reflect", "flush"):
                    out.append((name, None))
                elif sg.is_full_eval(c):
                    res = next((rh._text(x) for x in msgs[k + 1:] if x.get("role") == "tool" and x.get("tool_call_id") == c.get("id")), "")
                    if res.startswith("[harness] Not run"):   # a refused re-evaluation of an unchanged workspace
                        out.append(("refused", None))
                        continue
                    s = SCORE.search(res)
                    out.append(("eval", float(s.group(1)) if s else None))   # None: it ran but broke the edit rules or failed
    return out


def summarise(row: dict) -> dict:
    ev = events(row)
    m = row["trace"].get("metrics") or {}
    evals = [i for i, (k, s) in enumerate(ev) if k == "eval"]
    prev_eval = -1
    ff = ra = 0
    for i in evals:
        if any(k == "forecast" for k, _ in ev[prev_eval + 1:i]):
            ff += 1
        nxt = next((k for k, _ in ev[i + 1:]), None)
        ra += nxt == "reflect"
        prev_eval = i
    flushes = [i for i, (k, _) in enumerate(ev) if k == "flush"]
    flat = 0
    for i in flushes:
        sc = [s for k, s in ev[:i] if k == "eval" and s is not None]
        if len(sc) >= 3 and max(sc[-2:]) <= max(sc[:-2]) + 0.005:
            flat += 1
    n = len(evals)
    scored = sum(ev[i][1] is not None for i in evals)
    return {"rollout_id": row["rollout_id"], "task": row["task"], "score": m.get("heldout_score"),
            "official_score": m.get("official_score"), "time_used_frac": m.get("time_used_frac"), "full_evals": n, "scored_evals": scored,
            "refused_evals": sum(k == "refused" for k, _ in ev),
            "forecast_first": ff / n if n else None, "reflect_after": ra / n if n else None,
            "flushes": len(flushes), "flat_before_flush": flat / len(flushes) if flushes else None,
            "forecasts": sum(k == "forecast" for k, _ in ev), "reflections": sum(k == "reflect" for k, _ in ev)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    rows = [summarise(r) for r in sg.load_rollouts(a.rollouts)]
    cols = list(rows[0]) if rows else []
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    print(" | ".join(cols))
    for r in sorted(rows, key=lambda r: r["rollout_id"]):
        print(" | ".join(f(r[c]) for c in cols))
    if a.csv and rows:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
