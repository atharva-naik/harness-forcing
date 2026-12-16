"""Summarise offline grid evaluations (scripts/time_aware/grid_eval.sh).

For each checkpoint, one row per condition (budget multiplier × λ): held-out score S, the
time cost λ·u/B, total reward R = S − λ·u/B, budget used u/B, the share of the budget spent
after the last held-out improvement, auto-submit rate, turns, and how many rollouts hit a
turn cap or the real-time limit (both should be ~0: the simulated clock should end
episodes). Then paired per-task contrasts:
- more time: S(4×) − S(1×) and S(16×) − S(1×), at each λ;
- the time price: u/B(λ=0.5) − u/B(λ=0), at each budget.
With two or more checkpoints, the first is the reference (usually "base") and each other
checkpoint gets the difference-in-differences of S on the budget contrasts, i.e. H1 on S.

    python scripts/time_aware/grid_report.py <out_dir_1> [<out_dir_2> ...] [--md report.md]

Each out_dir is one grid_eval.sh output; the checkpoint label is taken from its run name.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics as st
from collections import defaultdict

MULTS = ["1x", "4x", "16x"]
LAMS = ["0", "0.2", "0.5"]


def _lines(path):
    if path.endswith(".zst"):
        import pyzstd
        with pyzstd.open(path, "rt", encoding="utf-8") as f:
            yield from f
    else:
        with open(path) as f:
            yield from f


def load(out_dir: str) -> dict:
    """{(mult, lam): {problem_id: [rollout dicts]}} for one grid_eval output dir."""
    cells: dict = defaultdict(lambda: defaultdict(list))
    paths = glob.glob(os.path.join(out_dir, "**", "traces", "stream", "*.jsonl*"), recursive=True)
    paths += glob.glob(os.path.join(out_dir, "**", "traces.jsonl"), recursive=True)
    for p in paths:
        for line in _lines(p):
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["traces"][0]
            mult = r["env"]["name"].removeprefix("grid-")
            tid = r["task"]["data"]["id"]
            pid, _, lam = tid.partition("@lam")
            m = t.get("metrics") or {}
            reward = (t.get("rewards") or {}).get("score_minus_time", {}).get("score")
            cells[(mult, lam)][pid].append({
                "S": m.get("heldout_score", 0.0), "R": reward if reward is not None else 0.0,
                "used": m.get("time_used_frac", 0.0), "lam": m.get("lam", float(lam or 0)),
                "after": m.get("time_after_last_improvement_frac"),
                "auto": m.get("auto_submitted", 0.0),
                "turns": len([n for n in t.get("nodes", [])
                              if n.get("message", {}).get("role") == "assistant"]),
                "truncated": float(t.get("stop_condition") in ("max_turns_reached", "max_turns")),
                "timeout": float(bool(t.get("is_timeout"))),
                "error": float(bool(t.get("errors"))),
            })
    return cells


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def _task_means(cell: dict, key: str) -> dict:
    return {pid: _mean([r[key] for r in rs if not r["error"]]) for pid, rs in cell.items()}


def _paired(a: dict, b: dict, n_boot: int = 2000) -> str:
    """Mean of b − a over tasks present in both, with a 95% bootstrap CI."""
    common = [k for k in a if k in b]
    if not common:
        return "n/a"
    d = [b[k] - a[k] for k in common]
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    return f"{st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] (n={len(d)})"


def report(label: str, cells: dict) -> list[str]:
    out = [f"## {label}", "",
           "| budget | λ | n | S | λ·u/B | R | u/B | after last improvement | auto-submit | turns | capped | timed out | errors |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mult in MULTS:
        for lam in LAMS:
            rs = [r for rr in cells.get((mult, lam), {}).values() for r in rr]
            if not rs:
                continue
            ok = [r for r in rs if not r["error"]]
            f = lambda k: _mean([r[k] for r in ok])
            out.append(f"| {mult} | {lam} | {len(rs)} | {f('S'):.3f} | "
                       f"{_mean([r['lam'] * r['used'] for r in ok]):.3f} | {f('R'):.3f} | "
                       f"{f('used'):.2f} | {f('after'):.2f} | {f('auto'):.2f} | {f('turns'):.0f} | "
                       f"{_mean([r['truncated'] for r in rs]):.2f} | {_mean([r['timeout'] for r in rs]):.2f} | "
                       f"{_mean([r['error'] for r in rs]):.2f} |")
    out += ["", "More time, paired over tasks (S):", ""]
    for lam in LAMS:
        s1 = _task_means(cells.get(("1x", lam), {}), "S")
        for mult in ("4x", "16x"):
            out.append(f"- λ={lam}: S({mult}) − S(1x) = {_paired(s1, _task_means(cells.get((mult, lam), {}), 'S'))}")
    out += ["", "Time price, paired over tasks (u/B):", ""]
    for mult in MULTS:
        u0 = _task_means(cells.get((mult, "0"), {}), "used")
        out.append(f"- {mult}: u/B(λ=0.5) − u/B(λ=0) = {_paired(u0, _task_means(cells.get((mult, '0.5'), {}), 'used'))}")
    return out + [""]


def did(ref_label, ref, label, cells) -> list[str]:
    """H1 on S: (gain from more time after training) − (gain before), paired per task."""
    out = [f"## {label} vs {ref_label}: difference in differences of S", ""]
    for lam in LAMS:
        for mult in ("4x", "16x"):
            def gain(c):
                a = _task_means(c.get(("1x", lam), {}), "S")
                b = _task_means(c.get((mult, lam), {}), "S")
                return {k: b[k] - a[k] for k in a if k in b}
            out.append(f"- λ={lam}, {mult}: {_paired(gain(ref), gain(cells))}")
    return out + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dirs", nargs="+")
    ap.add_argument("--md")
    args = ap.parse_args()
    loaded = []
    for d in args.out_dirs:
        names = [os.path.basename(p) for p in glob.glob(os.path.join(d, "*")) if os.path.isdir(p)]
        label = names[0] if len(names) == 1 else os.path.basename(os.path.normpath(d))
        loaded.append((label, load(d)))
    lines = ["# Grid evaluation report", ""]
    for label, cells in loaded:
        lines += report(label, cells)
    for label, cells in loaded[1:]:
        lines += did(loaded[0][0], loaded[0][1], label, cells)
    text = "\n".join(lines)
    print(text)
    if args.md:
        with open(args.md, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
