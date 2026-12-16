"""Per-rollout timelines for Harness Forcing runs (user, Nov 21): each full official evaluation's visible score
against time used, and the flush points. Reads trace.info.jobs_timeline / flush_log when present (v5 on), else
rebuilds them from the messages (each evaluation result carries its score and a clock line; each flush card a
clock line).

    python forcing_timelines.py "<runs glob of monitors/file/traces/stream/*.jsonl.zst>" > timelines.json
"""
import glob
import json
import re
import sys

CLOCK = re.compile(r"\[clock\] used (?:(\d+)h )?(\d+)m")
SCORE = re.compile(r"official score over the visible settings: ([0-9.]+)")


def _read(path):
    raw = open(path, "rb").read()
    for mod in ("compression.zstd", "backports.zstd"):
        try:
            return __import__(mod, fromlist=["x"]).decompress(raw).decode()
        except ImportError:
            pass
    import zstandard, io
    return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read().decode()


def _minutes(text):
    m = CLOCK.search(text or "")
    return None if not m else int(m.group(1) or 0) * 60 + int(m.group(2))


def _text(m):
    c = m.get("content")
    return " ".join(x.get("text", "") for x in c if isinstance(x, dict)) if isinstance(c, list) else (c or "")


def from_messages(t):
    nodes = t["nodes"]
    evals, flushes, seen = [], [], set()
    for i, n in enumerate(nodes):
        m = n.get("message")
        if not m:
            continue
        txt = _text(m)
        restart = re.search(r"Your conversation was cleared for a fresh approach \(restart (\d+)", txt)
        if m.get("role") == "user" and restart:   # the flush card, inside the rebuilt context's first user message
            k = int(restart.group(1))
            if ("f", k) not in seen:
                seen.add(("f", k))
                flushes.append([_minutes(txt[restart.end():]), True])
            continue
        if m.get("role") != "tool":
            continue
        if "This full job took" in txt:
            mins, s = _minutes(txt.split("This full job took")[1]), SCORE.search(txt)
            key = ("e", mins, s and s.group(1), txt[:80])
            if key not in seen:
                seen.add(key)
                evals.append([mins, float(s.group(1)) if s else None, "Edits outside the allowed ranges" not in txt])
    return sorted(evals, key=lambda x: x[0] or 0), sorted(flushes)


out = []
for f in sorted(glob.glob(sys.argv[1])):
    for line in _read(f).splitlines():
        if not line.strip():
            continue
        for t in json.loads(line).get("traces", []):
            info, m = t.get("info", {}), t.get("metrics", {})
            if "jobs_timeline" in info:
                evals = [[(u or 0) / 60.0, s, not v] for u, mode, s, v in info["jobs_timeline"] if mode == "full"]
                flushes = [[e[1] / 60.0, bool(e[3]) if len(e) > 3 else True] for e in info.get("flush_log", [])]
            else:
                evals, flushes = from_messages(t)
            budget_min = t["task"]["data"]["budget_s"] / 60.0
            out.append({"run": f.split("/")[5], "task": t["task"]["data"]["problem"]["task"], "budget_min": budget_min,
                        "evals": evals, "flushes": flushes, "heldout": m.get("heldout_score"),
                        "official": m.get("official_score"), "time_used_min": (m.get("time_used_frac") or 0) * budget_min})
json.dump(out, sys.stdout)
