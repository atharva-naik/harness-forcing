"""Who is running which piece of work, so two people never run the same plan (Nov 24, experiment 3 coordination).

An append-only JSON-lines log on the shared Chalk volume (mounted at /mnt/backup on every sandbox provisioned with
chalk_provision.sh). The latest record per item wins. Check before launching; claim when you launch; mark done or
release when you stop.

    python claims.py list
    python claims.py check  <item>                      # exit 1 if someone else holds it
    python claims.py claim  <item> --by krish --where mlsb-k1 [--note "..."]
    python claims.py done   <item> --by krish [--note "outputs in /mnt/backup/..."]
    python claims.py release <item> --by krish [--note "stopped: ..."]

Items for experiment 3: dataA_part1, dataA_part2, rewrite_v1, sft_dataA_v1, eval_sft_lite16, eval_sft_large.
A claim older than --stale-hours (default 12) with no update is reported as stale, not as free: ask its owner.
"""

from __future__ import annotations

import argparse
import getpass
import json
import socket
import sys
import time
from pathlib import Path

LOG = Path("/mnt/backup/coordination/claims.jsonl")


def records(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(l) for l in log.read_text().splitlines() if l.strip()]


def state(log: Path) -> dict[str, dict]:
    out = {}
    for r in records(log):
        out[r["item"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "check", "claim", "done", "release", "heartbeat"])
    ap.add_argument("item", nargs="?")
    ap.add_argument("--by", default=getpass.getuser())
    ap.add_argument("--where", default=socket.gethostname())
    ap.add_argument("--note", default="")
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--stale-hours", type=float, default=12.0)
    a = ap.parse_args()
    log = Path(a.log)
    st = state(log)
    now = time.time()
    if a.cmd == "list":
        for item, r in sorted(st.items()):
            age = (now - r["t"]) / 3600
            flag = " (STALE: ask the owner)" if r["status"] == "running" and age > a.stale_hours else ""
            print(f"{item:20s} {r['status']:9s} by {r['by']:10s} on {r['where']:12s} {age:5.1f} h ago{flag}  {r.get('note', '')}")
        return
    if not a.item:
        sys.exit("item required")
    cur = st.get(a.item)
    if a.cmd == "check":
        if cur and cur["status"] == "running" and cur["by"] != a.by:
            print(f"HELD: {a.item} is running by {cur['by']} on {cur['where']} since "
                  f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(cur['t']))}: {cur.get('note', '')}")
            sys.exit(1)
        print(f"free: {a.item}" + (f" (last: {cur['status']} by {cur['by']})" if cur else ""))
        return
    if a.cmd == "claim" and cur and cur["status"] == "running" and cur["by"] != a.by:
        sys.exit(f"refused: {a.item} is running by {cur['by']} on {cur['where']}; coordinate first")
    if a.cmd == "claim" and cur and cur["status"] == "done":
        sys.exit(f"refused: {a.item} is already done ({cur.get('note', '')})")
    status = {"claim": "running", "heartbeat": "running", "done": "done", "release": "free"}[a.cmd]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps({"item": a.item, "status": status, "by": a.by, "where": a.where, "note": a.note, "t": now}) + "\n")
    print(f"{a.item}: {status} by {a.by} on {a.where}")


if __name__ == "__main__":
    main()
