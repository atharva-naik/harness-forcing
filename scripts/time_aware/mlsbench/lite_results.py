"""Per-task table and time-used figure for MLS-Bench-Lite sweep arms.

Each arm is NAME=GLOB:LABEL: every eval under the run dirs matching GLOB whose run name is LABEL. A
task that ran more than once in an arm (reruns after infrastructure fixes) counts its latest
finished rollout, as in docs/time_aware/MLSBENCH_LITE_RESULTS.md. Everything comes from the eval
traces (`<run>/[<task>/]<label>/monitors/file/traces/stream/*.jsonl[.zst]`), which hold each
rollout's metrics, including its clock: time used (to the explicit submission, or the whole budget
when it was auto-submitted at the deadline), split into thinking, shell and job time.

    python scripts/time_aware/mlsbench/lite_results.py --out <dir> \
        --arm '4B 1 h=<runs>/lite_4b_1h:base-qwen35-4b-think-1h' \
        --arm '4B 5 h=<runs>/lite_base_5h_think*:base-qwen35-4b-think' \
        --arm '4B 10 h=<runs>/lite_4b_10h:base-qwen35-4b-think-10h'

Writes <out>/lite_results.csv (one row per arm and task), prints a summary per arm and, when
matplotlib is installed, <out>/time_used.png (one row of dots per arm: each task's time used as a
fraction of the budget, by outcome; arms in the fixed categorical order, at most 3) and, per arm,
<out>/time_used_tasks_<arm>.png (one row per task: hours used before it stopped, and its score).

An arm can also come from a CSV this script (or docs/time_aware/mlsbench_lite_qwen35_4b.csv) wrote,
with --arm-csv NAME=PATH; columns without a budget take --budget-hours.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import re
import statistics
import subprocess
from pathlib import Path

FIELDS = ("heldout_score", "official_score", "submission_violated", "fallback_used", "time_used_frac",
          "explicit_submit", "auto_submitted", "n_jobs", "agent_time_frac", "shell_time_frac",
          "job_time_frac", "budget_hours", "debug_job_calls", "run_job_calls")
# categorical slots 1-3 of the reference palette (validated all-pairs, light surface)
ARM_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def read_trace(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix != ".zst":
        return raw.decode()
    for mod in ("compression.zstd", "backports.zstd"):
        try:
            return __import__(mod, fromlist=["decompress"]).decompress(raw).decode()
        except ImportError:
            pass
    try:
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read().decode()
    except ImportError:
        return subprocess.run(["zstd", "-dc", str(path)], check=True, capture_output=True).stdout.decode()


def find_metrics(o):
    if isinstance(o, dict):
        m = o.get("metrics")
        if isinstance(m, dict) and "heldout_score" in m:
            return m
        o = o.values()
    if isinstance(o, (list, type({}.values()))):
        for v in o:
            m = find_metrics(v)
            if m is not None:
                return m
    return None


def rollouts(pattern: str, label: str):
    """(task, metrics, finish time) of every finished rollout under the run dirs matching `pattern`."""
    for run in sorted(glob.glob(pattern)):
        for f in sorted(Path(run).glob(f"**/{label}/monitors/file/traces/stream/*.jsonl*")):
            if f.suffix == ".jsonl" and f.with_suffix(".jsonl.zst").exists():
                continue  # the same records, compressed
            for line in read_trace(f).splitlines():
                rec = json.loads(line)
                tid = ((rec.get("task") or {}).get("data") or {}).get("id") if isinstance(rec.get("task"), dict) else None
                if not tid:   # not the env name, mlsbench-lite, which every record also contains
                    tid = next((m for m in re.findall(r'"id":\s*"(mlsbench-[a-z0-9-]+)"', line) if m != "mlsbench-lite"), None)
                m = find_metrics(rec)
                if m is not None:   # run_job calls that asked for the debug mode (MLS-Bench has none)
                    m = {**m, "debug_job_calls": len(re.findall(r'mode\\*"\s*:\s*\\*"debug', line)),
                         "run_job_calls": len(re.findall(r'"name\\*"\s*:\s*\\*"run_job', line))}
                if tid and m:
                    yield tid.removeprefix("mlsbench-"), m, f.stat().st_mtime, str(f.relative_to(run).parts[0]), run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], help="NAME=GLOB:LABEL")
    ap.add_argument("--arm-csv", action="append", default=[], help="NAME=PATH of an earlier results CSV")
    ap.add_argument("--budget-hours", type=float, default=5.0, help="for CSV rows without budget_hours")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    arms: dict[str, dict[str, dict]] = {}
    for spec in a.arm_csv:
        name, path = spec.split("=", 1)
        rows = {}
        for r in csv.DictReader(open(path)):
            if r.get("arm", name) != name or not r.get("time_used_frac"):
                continue  # another arm's row, or a task that did not run
            num = lambda k, d=0.0: float(r[k]) if r.get(k) not in (None, "") else d
            sub = num("explicit_submit")
            rows[r["task"]] = {**{k: num(k) for k in FIELDS}, "explicit_submit": sub,
                               "auto_submitted": num("auto_submitted", 1.0 - sub),
                               "budget_hours": num("budget_hours", a.budget_hours), "run": r.get("run", "")}
        arms[name] = rows
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        pattern, label = rest.rsplit(":", 1)
        latest: dict[str, dict] = {}
        for task, m, t, _, run in rollouts(pattern, label):
            if task not in latest or t > latest[task]["_t"]:
                latest[task] = {**{k: m.get(k) for k in FIELDS}, "_t": t, "run": Path(run).name}
        arms[name] = latest

    with (a.out / "lite_results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("arm", "task", "run", *FIELDS, "time_used_h"))
        for name, rows in arms.items():
            for task in sorted(rows):
                r = rows[task]
                w.writerow((name, task, r["run"], *(r[k] for k in FIELDS),
                            round((r["time_used_frac"] or 0) * (r["budget_hours"] or 0), 3)))

    for name, rows in arms.items():
        rs = list(rows.values())
        if not rs:
            print(f"{name}: no finished rollouts")
            continue
        s = [r["heldout_score"] or 0 for r in rs]
        print(f"{name}: {len(rs)} tasks, mean S {statistics.mean(s):.3f}, {sum(x > 0 for x in s)} above 0, "
              f"{sum(bool(r['submission_violated']) for r in rs)} violated, "
              f"{sum(bool(r['explicit_submit']) for r in rs)} submitted early, "
              f"median time used {statistics.median(r['time_used_frac'] or 0 for r in rs):.1%} of "
              f"{rs[0]['budget_hours']:g} h, median jobs {statistics.median(r['n_jobs'] or 0 for r in rs):g}")
    plot(arms, a.out / "time_used.png")
    for name, rows in arms.items():
        plot_tasks(name, rows, a.out / f"time_used_tasks_{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')}.png")


def plot(arms: dict[str, dict[str, dict]], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print("matplotlib not installed: no figure")
        return
    if len(arms) > len(ARM_COLORS):
        print(f"more than {len(ARM_COLORS)} arms: split them over several figures; no figure")
        return
    ink, muted, surface = "#2b2b29", "#6f6e69", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.8 * len(arms)), facecolor=surface)
    ax.set_facecolor(surface)
    names = list(arms)
    for i, name in enumerate(names):
        y0 = len(names) - 1 - i
        rows = sorted(arms[name].items())
        for j, (task, r) in enumerate(rows):
            x = r["time_used_frac"] or 0
            y = y0 + (j / max(1, len(rows) - 1) - 0.5) * 0.5  # spread the tasks of an arm vertically
            violated = bool(r["submission_violated"])
            kw = dict(s=64, color=ARM_COLORS[i], edgecolors=surface, linewidths=1.0, zorder=3)
            if r["auto_submitted"]:
                ax.scatter([x], [y], marker="s", **kw)
            elif violated:
                ax.scatter([x], [y], marker="X", **kw)
            else:
                ax.scatter([x], [y], marker="o", **kw)
        med = statistics.median(r["time_used_frac"] or 0 for _, r in rows) if rows else 0
        ax.plot([med, med], [y0 - 0.35, y0 + 0.35], color=ink, linewidth=2, zorder=4)
    ax.set_yticks(range(len(names)), labels=list(reversed(names)), color=ink)
    ax.set_xlim(-0.02, 1.04)
    ax.set_xlabel("time used before submission (fraction of the budget)", color=muted)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(colors=muted, length=0)
    handles = [Line2D([], [], marker="o", linestyle="", color=muted, label="submitted, valid"),
               Line2D([], [], marker="X", linestyle="", color=muted, label="submitted, broke edit rules"),
               Line2D([], [], marker="s", linestyle="", color=muted, label="auto-submitted at the deadline"),
               Line2D([], [], color=ink, linewidth=2, label="median")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, frameon=False,
              fontsize=8, labelcolor=muted)
    ax.set_title("MLS-Bench-Lite: when each task's agent stopped", color=ink, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=surface)
    print(f"figure: {path}")


def plot_tasks(name: str, rows: dict[str, dict], path: Path) -> None:
    """One row per task, sorted by time used: the hours its agent worked before it submitted (or
    the whole budget, at the deadline), on a log axis, by outcome; the task's score at the right."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        return
    if not rows:
        return
    ink, muted, surface, color = "#2b2b29", "#6f6e69", "#fcfcfb", ARM_COLORS[0]
    order = sorted(rows, key=lambda t: (rows[t]["time_used_frac"] or 0))
    budget = max(r["budget_hours"] or 0 for r in rows.values())
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.24 * len(order)), facecolor=surface)
    ax.set_facecolor(surface)
    lo = 1 / 60  # 1 minute
    for y, t in enumerate(order):
        r = rows[t]
        h = max(lo, (r["time_used_frac"] or 0) * (r["budget_hours"] or budget))
        marker = "s" if r["auto_submitted"] else ("X" if r["submission_violated"] else "o")
        ax.plot([lo, h], [y, y], color="#e4e3df", linewidth=2, zorder=1, solid_capstyle="round")
        ax.scatter([h], [y], marker=marker, s=56, color=color, edgecolors=surface, linewidths=1.0, zorder=3)
        s = r["heldout_score"] or 0
        ax.text(1.01, y, f"{s:.2f}" if s > 0 else "0", transform=ax.get_yaxis_transform(), va="center",
                ha="left", fontsize=8, color=ink if s > 0 else muted)
    ax.text(1.01, len(order) - 0.2, "score", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=8, color=muted)
    ax.axvline(budget, color=muted, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    ax.text(budget, -1.1, f"budget {budget:g} h", ha="right", va="top", fontsize=8, color=muted)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ticks = [t for t in (1 / 60, 5 / 60, 15 / 60, 0.5, 1, 2, 5, 10) if t <= budget * 1.01]
    ax.set_xticks(ticks, labels=[f"{t * 60:.0f} min" if t < 1 else f"{t:g} h" for t in ticks])
    ax.set_xlim(lo * 0.8, budget * 1.15)
    ax.set_ylim(-1.6, len(order) - 0.4)
    ax.set_yticks(range(len(order)), labels=order, fontsize=8, color=ink)
    ax.set_xlabel("time the agent worked before stopping (log scale)", color=muted)
    ax.grid(axis="x", color="#ecebe7", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c2")
    ax.tick_params(colors=muted, length=0)
    med = statistics.median((r["time_used_frac"] or 0) * (r["budget_hours"] or budget) for r in rows.values())
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label="submitted"),
               Line2D([], [], marker="X", linestyle="", color=color, label="submitted, broke the edit rules"),
               Line2D([], [], marker="s", linestyle="", color=color, label="still working at the deadline")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False,
              fontsize=8, labelcolor=muted, handletextpad=0.3, columnspacing=1.2)
    ax.set_title(f"{name}: time used per MLS-Bench-Lite task (median {med * 60:.0f} min of {budget:g} h)",
                 color=ink, loc="left", fontsize=10, pad=22)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=surface)
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
