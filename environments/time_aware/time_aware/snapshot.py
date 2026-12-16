"""Workspace snapshots for debugging and hindsight replay (AdaPRA-style).

A short script runs inside the rollout's runtime and lists the workspace: small text
files inline, everything else by size and hash. The toolset stores only the files that
changed since the previous snapshot after every job, and the task stores a full snapshot
at the end of the rollout. Snapshots go to /scratch (never the home directory); the
backup timer copies them to /data/tir.
"""

from __future__ import annotations

import json
import os

SNAPSHOT_DIR = os.environ.get("TIME_AWARE_SNAPSHOT_DIR", "/scratch/mar_rl/snapshots")

SNAPSHOT_SCRIPT = r"""
import hashlib, json, os, sys
root = sys.argv[1]; inline_max = 65536; inline_total = 2_000_000
skip_dirs = {"__pycache__", ".git"}
out = []; used = 0
for d, dirs, files in os.walk(root):
    dirs[:] = sorted(x for x in dirs if x not in skip_dirs and not x.startswith(".vf-"))
    for f in sorted(files):
        p = os.path.join(d, f); rel = os.path.relpath(p, root)
        try:
            data = open(p, "rb").read()
        except OSError:
            continue
        e = {"path": rel, "size": len(data), "md5": hashlib.md5(data).hexdigest()}
        if len(data) <= inline_max and used + len(data) <= inline_total:
            try:
                e["content"] = data.decode("utf-8"); used += len(data)
            except UnicodeDecodeError:
                pass
        out.append(e)
print("__TA_SNAPSHOT__" + json.dumps(out))
"""


def parse(stdout: str) -> list[dict] | None:
    i = stdout.rfind("__TA_SNAPSHOT__")
    if i < 0:
        return None
    return json.loads(stdout[i + len("__TA_SNAPSHOT__"):].strip())


def changed_since(files: list[dict], seen: dict[str, str]) -> list[dict]:
    """Entries whose content differs from the `seen` path->md5 map (new or modified)."""
    return [f for f in files if seen.get(f["path"]) != f["md5"]]


def write(rollout_key: str, name: str, payload: dict) -> str | None:
    """Write one snapshot JSON under SNAPSHOT_DIR/<rollout_key>/; best effort."""
    try:
        d = os.path.join(SNAPSHOT_DIR, rollout_key)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{name}.json")
        with open(path, "w") as f:
            json.dump(payload, f)
        return path
    except OSError:
        return None
