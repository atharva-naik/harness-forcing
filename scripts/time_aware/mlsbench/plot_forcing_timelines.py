"""Score vs time per task for Harness Forcing rollouts, with the flush points (user, Nov 21).

    python plot_forcing_timelines.py <timelines.json> <out.png> [--baseline <sweep_results.csv>] [--title ...]

Points: each full official evaluation's visible score (hollow: broke the edit rules). Line: the best valid visible
score so far. Dashed verticals: flushes (restarts). Star: the final held-out score at the submission time; dotted
horizontal: the plain-harness baseline's held-out score (27B, 5 h)."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

ap = argparse.ArgumentParser()
ap.add_argument("timelines"); ap.add_argument("out")
ap.add_argument("--baseline", default=""); ap.add_argument("--title", default="")
a = ap.parse_args()
rows = sorted(json.load(open(a.timelines)), key=lambda r: r["task"])
base = {}
if a.baseline:
    base = {r["task"]: float(r["heldout_score"]) for r in csv.DictReader(open(a.baseline)) if r["arm"] == "27B 5 h"}
n = len(rows); cols = 3; nr = (n + cols - 1) // cols
fig, axes = plt.subplots(nr, cols, figsize=(4.2 * cols, 2.9 * nr), squeeze=False)
for ax, r in zip(axes.flat, rows):
    ev = [e for e in r["evals"] if e[0] is not None]
    xs_v = [e[0] for e in ev if e[1] is not None and e[2]]; ys_v = [e[1] for e in ev if e[1] is not None and e[2]]
    xs_i = [e[0] for e in ev if e[1] is not None and not e[2]]; ys_i = [e[1] for e in ev if e[1] is not None and not e[2]]
    best, bx, by = -1, [], []
    for e in ev:
        if e[1] is not None and e[2] and e[1] > best:
            best = e[1]
        if best >= 0:
            bx.append(e[0]); by.append(best)
    if bx:
        ax.step(bx + [r["time_used_min"]], by + [by[-1]], where="post", color=BLUE, lw=2, label="best valid visible")
    ax.scatter(xs_v, ys_v, s=22, color=BLUE, zorder=3, edgecolor="#fcfcfb", linewidth=1, label="evaluation (visible)")
    if xs_i:
        ax.scatter(xs_i, ys_i, s=26, facecolor="none", edgecolor=INK2, zorder=3, label="broke edit rules")
    for k, f in enumerate(r["flushes"]):
        if f[0] is not None:
            ax.axvline(f[0], color=INK2, lw=1, ls="--", label="flush (restart)" if k == 0 else None)
    if r.get("heldout") is not None:
        ax.scatter([r["time_used_min"]], [r["heldout"]], marker="*", s=110, color=ORANGE, zorder=4,
                   edgecolor="#fcfcfb", linewidth=0.8, label="final held-out")
    if r["task"] in base:
        ax.axhline(base[r["task"]], color=AQUA, lw=1.5, ls=":", label="plain-harness held-out")
    ax.set_xlim(0, r["budget_min"]); ax.set_title(r["task"], fontsize=9, color=INK, loc="left")
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
for ax in axes.flat[n:]:
    ax.axis("off")
for ax in axes[:, 0]:
    ax.set_ylabel("score", fontsize=8, color=INK2)
for ax in axes[-1, :]:
    ax.set_xlabel("time used (min of 5 h)", fontsize=8, color=INK2)
h, l = [], []
for ax in axes.flat:
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l:
            h.append(hh); l.append(ll)
fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8)
fig.suptitle(a.title, fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig(a.out, dpi=160)
print(a.out)
