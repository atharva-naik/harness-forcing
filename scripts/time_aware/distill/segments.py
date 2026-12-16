"""Context segments of Harness Forcing rollouts, with what the harness did in them (Nov 24, blog experiment 3).

One rollout is a tree of messages (trace["nodes"]) and a list of model calls (trace["calls"]). A context segment is
the path from the root to a model call whose context was not continued: the turns between two context resets (a
flush, or the plain harness's compaction). rewrite_harness.chains() returns those paths and drops discarded turns (a
resampled call: its node shares a parent with the next call's node).

On top of that, this module marks the turns the harness forced. Forced calls leave no text in the conversation, so
they are found from structure:
- forecast_first: the kept call that replaced a discarded turn (v5d forecast-first resampling);
- reflect_after_eval: the reflect call that directly follows a full evaluation's result (force_reflect_live);
- restart: every flush call (forced by the plateau judge or the fallback rule; untrained models never call flush);
- resampled_text: the kept call that replaced a discarded text-only reply (TA_RESAMPLE_ON_TEXT).
The rewriter checks that the reasoning before each forced turn motivates it.

    from segments import load_rollouts, segments_of
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rewrite_harness as rh  # noqa: E402

FULL_EVAL_TOOLS = ("run_job", "run_job_settings", "run_job_exp")


def _args(call: dict) -> dict:
    a = call.get("arguments")
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a or "{}")
    except ValueError:
        return {}


def call_name(call: dict) -> str:
    return (call.get("function") or call).get("name") or ""


def call_args(call: dict) -> dict:
    return _args(call.get("function") or call)


def is_full_eval(call: dict) -> bool:
    return call_name(call) in FULL_EVAL_TOOLS and call_args(call).get("mode", "full") == "full"


def trace_files(out_dirs: list[str]) -> list[str]:
    fs = []
    for d in out_dirs:
        fs += sorted(set(glob.glob(os.path.join(d, "**", "monitors", "file", "traces", "stream", "*.jsonl.zst"), recursive=True)))
    return fs


def trace_task(t: dict) -> str:
    p = ((t.get("task") or {}).get("data") or {}).get("problem") or {}
    return p.get("task") or p.get("id") or "?"   # MLS-Bench: the task name


def load_rollouts(out_dirs: list[str]) -> list[dict]:
    """Every trace under an out dir: MLS-Bench plans write <out>/<task>/<label>/monitors/file/traces/stream/,
    proxy grid evals <out>/<label>/monitors/file/traces/stream/ with many rollouts per file."""
    rows = []
    for f in trace_files(out_dirs):
        parts = Path(f).parts
        i = parts.index("monitors")
        label = parts[i - 1]
        for line in rh._read(f).splitlines():
            if not line.strip():
                continue
            for t in json.loads(line).get("traces", []):
                task = trace_task(t)
                base = next((d for d in out_dirs if f.startswith(os.path.join(d, ""))), str(Path(*parts[:i - 1])))
                rows.append({"trace": t, "file": f, "out_dir": base, "task": task, "label": label,
                             "rollout_id": f"{os.path.basename(base.rstrip('/'))}/{task}/{label}/{t.get('id', '')}"})
    return rows


def _paths(trace: dict):
    """(segments as lists of node ids, the set of discarded node ids, kept node id -> discarded sibling ids)."""
    nodes = trace["nodes"]
    calls = [c for c in trace["calls"] if c.get("node") is not None]
    par = lambda c: nodes[c["node"]].get("parent") if 0 <= c["node"] < len(nodes) else None
    discarded = {calls[k]["node"] for k in range(len(calls) - 1)
                 if par(calls[k]) is not None and par(calls[k]) == par(calls[k + 1])}
    replaced = {}
    for k in range(len(calls) - 1):
        if calls[k]["node"] in discarded:
            nxt = next((c["node"] for c in calls[k + 1:] if c["node"] not in discarded and par(c) == par(calls[k])), None)
            if nxt is not None:
                replaced.setdefault(nxt, []).append(calls[k]["node"])
    ends = [c["node"] for c in calls if c["node"] not in discarded]
    anc, paths = set(), {}
    for e in ends:
        path, i = [], e
        while i is not None and 0 <= i < len(nodes) and "message" in nodes[i]:
            path.append(i)
            i = nodes[i].get("parent")
        paths[e] = path[::-1]
        anc.update(path[1:])
    segs = [p for e, p in paths.items() if e not in anc or e == ends[-1]]
    return segs, discarded, replaced


def forced_turns(msgs: list[dict], node_ids: list[int], nodes: list[dict], replaced: dict) -> list[dict]:
    """Indices (into msgs) of the turns the harness forced, with the kind."""
    out = []
    for k, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        names = [call_name(c) for c in m.get("tool_calls") or []]
        nid = node_ids[k]
        if nid in replaced:
            gone = [nodes[d].get("message") or {} for d in replaced[nid]]
            if any(not (g.get("tool_calls") or []) for g in gone):
                out.append({"index": k, "kind": "resampled_text"})
            if "forecast" in names and any(any(is_full_eval(c) for c in g.get("tool_calls") or []) for g in gone):
                out.append({"index": k, "kind": "forecast_first"})
        if "reflect" in names:
            prev_a = next((j for j in range(k - 1, -1, -1) if msgs[j].get("role") == "assistant"), None)
            if prev_a is not None and any(is_full_eval(c) for c in msgs[prev_a].get("tool_calls") or []):
                out.append({"index": k, "kind": "reflect_after_eval"})
        if "flush" in names:
            out.append({"index": k, "kind": "restart"})
    return out


def segments_of(row: dict) -> list[dict]:
    """The rollout's context segments, each with its harness interventions and forced turns."""
    t = row["trace"]
    nodes = t["nodes"]
    segs, discarded, replaced = _paths(t)
    out = []
    for n, ids in enumerate(segs):
        msgs = [nodes[i]["message"] for i in ids]
        forced = forced_turns(msgs, ids, nodes, replaced)
        out.append({"rollout_id": row["rollout_id"], "task": row["task"], "segment": n, "n_segments": len(segs),
                    "messages": msgs, "node_ids": ids,
                    "interventions": rh.interventions(msgs),
                    "forced": sorted(forced, key=lambda f: f["index"]),
                    "tools": t.get("tools") or [],
                    "prompt": (t.get("task") or {}).get("data", {}).get("prompt", "")})
    return out


def later_user_messages(msgs: list[dict]) -> list[int]:
    """Indices of user messages after the first one. In a training sample there must be none: the Qwen3.5 template
    keeps reasoning only for assistant turns after the last user message, so a later one changes the context."""
    users = [k for k, m in enumerate(msgs) if m.get("role") == "user"]
    return users[1:]


def cut_at_repeated_submit(msgs: list[dict], keep: int = 1) -> tuple[list[dict], int | None]:
    """Cut a segment before its (keep + 1)-th submit turn (Nov 24). In use-the-whole-budget mode an early submit is
    intercepted and the session goes on; some agents then submit again and again until time runs out (up to 468
    times in the Nov 24 proxy smoke). The turns from the second submit on are a loop, not behaviour worth learning;
    the part before it is kept. Returns (messages, index cut at or None)."""
    seen = 0
    for k, m in enumerate(msgs):
        if m.get("role") == "assistant" and any(call_name(c) == "submit" for c in m.get("tool_calls") or []):
            seen += 1
            if seen > keep:
                return msgs[:k], k
    return msgs, None
