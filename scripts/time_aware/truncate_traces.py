"""Lightweight copies of rollout traces for the home directory.

Full traces stay on /scratch (backed up to /data/tir). This writes a truncated copy of
each trace file under outputs/time_aware/trajectories/ in the repo (gzipped jsonl, not in
git): token ids, logprobs, per-token masks and other tensor fields are dropped, and long strings (tool outputs, file dumps) are cut
to their head and tail. Handles vf-eval `traces.jsonl` and prime-rl's compressed
`monitors/file/traces/stream/*.jsonl.zst`. Files whose copy is newer than the source are
skipped, so it is cheap to run often (the backup timer runs it).

    python scripts/time_aware/truncate_traces.py [--src $MAR_SCRATCH/runs]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os

DROP_KEYS = {"tokens", "token_ids", "prompt_ids", "completion_ids", "logprobs",
             "prompt_logprobs", "completion_logprobs", "mm_token_type_id_map",
             "completion_mask", "routed_experts", "prompt_mask", "mask", "is_content"}
HEAD, TAIL, LIMIT = 1200, 400, 2000

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DST = os.path.join(REPO, "outputs", "time_aware", "trajectories")


def shrink(x):
    if isinstance(x, dict):
        return {k: shrink(v) for k, v in x.items() if k not in DROP_KEYS}
    if isinstance(x, list):
        return [shrink(v) for v in x]
    if isinstance(x, str) and len(x) > LIMIT:
        return f"{x[:HEAD]}\n…[{len(x) - HEAD - TAIL} chars truncated]…\n{x[-TAIL:]}"
    return x


def lines(path: str):
    if path.endswith(".zst"):
        import pyzstd  # what prime-rl itself uses for its trace streams
        with pyzstd.open(path, "rt", encoding="utf-8") as f:
            yield from f
    else:
        with open(path) as f:
            yield from f


def sources(src: str):
    for d, _, files in os.walk(src):
        for name in files:
            p = os.path.join(d, name)
            # the live stream segment is plain .jsonl; rotated segments are .jsonl.zst
            if name == "traces.jsonl" or ("/traces/stream" in p and name.endswith((".jsonl", ".jsonl.zst"))):
                yield p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(os.environ.get("MAR_SCRATCH", "/scratch/mar_rl"), "runs"))
    ap.add_argument("--dst", default=DEFAULT_DST)
    args = ap.parse_args()
    n_done = 0
    for p in sources(args.src):
        rel = os.path.relpath(p, args.src).removesuffix(".zst") + ".gz"
        out = os.path.join(args.dst, rel)
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(p):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".tmp"
        with gzip.open(tmp, "wt") as fo:
            for line in lines(p):
                line = line.strip()
                if not line:
                    continue
                try:
                    fo.write(json.dumps(shrink(json.loads(line))) + "\n")
                except json.JSONDecodeError:
                    continue
        os.replace(tmp, out)
        n_done += 1
    print(f"truncated {n_done} trace files -> {args.dst}")


if __name__ == "__main__":
    main()
