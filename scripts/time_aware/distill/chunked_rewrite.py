"""Rewriter v2 for harness distillation: a harness-driven, chunked pass over raw transcripts (Nov 24).

Why: the first raw-mode rewriter (agentic_rewrite.py --raw, Nov 22) left coverage to the model, kept only its last 24
steps, and ran without thinking; it forgot what it had read, looped, and made almost no edits. Here the CODE walks the
transcript and the model only edits:

1. The segment is split into chunks of about CHUNK_CHARS characters (whole messages; about 20-25k tokens).
2. Two passes over all chunks. Each chunk is one short episode for the model, with:
   - the chunk itself (assistant turns in full, long tool results as head + tail);
   - a card: every harness intervention and every forced turn in the segment (marked if in this chunk), the running
     notes (the rewriter's memory across chunks and passes) and the change log so far;
   - tools: edit, delete_message, drop_call, delete_from_result, truncate_at, note, search, read (read-only context
     from other chunks), and done_chunk to move on.
   Its own steps within a chunk stay in context (a chunk is small), thinking on.
3. After pass 2 the programmatic gates of agentic_rewrite.gates() run. If they fail, one repair episode gets the gate
   messages and the messages they point to. Then the gates and the supervisor audit run again.
4. Every segment goes through the model (Dec 2, user); before, segments with no intervention or forced turn skipped it.
5. --causal (Dec 1): one forward pass in which each chunk sees and edits only messages up to its own end (read, search,
   the card and the notes are limited to that horizon; repair runs per problem position with the same limit), so no
   later turn can leak into an earlier rewrite.
6. A segment is first cut before its second submit turn (segments.cut_at_repeated_submit): a submit loop at the end of
   the budget is not behaviour worth learning (Nov 24 proxy smoke: up to 468 intercepted submits in one rollout).

Each finished segment is appended to <out>/segments.jsonl at once (a crash loses at most the running segments), and a
rerun skips segments already there. A review file <out>/segments.md shows each change as a diff.

    python chunked_rewrite.py --rollouts <out_dir> [<out_dir> ...] --out <dir> --base-url http://localhost:8003/v1 \
        [--accepted <check_rollouts.json>] [--max-segments N] [--sample --seed 0] [--concurrency 4]
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import random
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentic_rewrite as ar  # noqa: E402
import rewrite_harness as rh  # noqa: E402
import segments as sg  # noqa: E402

CHUNK_CHARS = 90_000         # characters of rendered messages per chunk (about 20-25k tokens)
RESULT_HEAD, RESULT_TAIL = 2500, 3500   # a long tool result is shown as head + tail (harness text sits at the end)
FIELD_MAX = 40_000           # an assistant field longer than this is shown with its middle elided
CHUNK_STEPS = 30             # model calls per chunk episode
REPAIR_STEPS = 30
PASSES = 2
MAX_TOKENS = 16_000
TEMPERATURE = 0.6


SYSTEM = """You are cleaning an AI research agent's transcript for supervised fine-tuning. While the agent worked, a \
supervising harness steered it. The harness:
- inserted messages and lines marked [harness]: answers to submits that did not end the session ("Submission \
recorded ... the session continues"), refusals of re-evaluations of an unchanged workspace, continuation messages \
after the agent ended a turn without a tool call;
- made the agent call some tools at chosen moments: a forecast before a full evaluation, a reflect after it, a flush \
(restart with a fresh context) when its plateau reviewer judged that the agent's current idea had stopped paying off.

The training data must read as if the harness never existed and every decision were the agent's own. The tool calls \
stay (they are the behaviour we want the model to learn); what must change is anything that shows the harness.

Your tools:
- delete_message(i): remove a harness message, or an agent turn that only responded to the harness (for example a turn \
whose only call was a submit answered "Submission recorded"); deleting an agent turn also deletes its call results.
- drop_call(i, call_id): remove one call (and its result) from an agent turn that made other calls too.
- delete_from_result(i, find): delete harness text from a tool result (deletion only; results are otherwise fixed).
- edit(i, field, find, replace): edit the agent's own words; field is reasoning, content, or a free-text argument \
(summary of flush, note of reflect, purpose of run_experiment). `find` must occur exactly once in that field.
- truncate_at(i): cut the transcript before message i, when the agent acted on information only the harness gave it.
- note(text): add to your memory, which you keep across chunks and passes.
- search(pattern), read(start, end): look elsewhere in the transcript (read-only).
- done_chunk(): this chunk is clean; move on.

Rules:
- The agent must never refer to, quote, paraphrase, or depend on harness text, a rule it was told, a reviewer, a \
supervisor, a refusal, being required or asked to do something, or a submission that did not happen. Restating a \
harness rule in the agent's voice is also a leak.
- Before a forced turn (listed on the card), the agent's reasoning must motivate the action from what it could see: \
for a forecast, that an expensive evaluation is next and a prediction helps; for a reflect, that the evaluation result \
deserves a note; for a flush, that its recent scores show the current idea has stopped improving and a fresh start \
with a different idea is worth it. If the reasoning already does that, change nothing. If it says it was told, \
required or forced, or calls the action out of nowhere, edit it minimally so it follows from the agent's own evidence.
- No hindsight (Dec 1): an edit at message i may use only what the agent had seen or done by message i. Never let \
later results, later ideas or how the episode turned out shape an earlier rewrite (no "this will not work", no \
foreshadowing of a later restart or score).
- Never write a number, score, time or job id the agent could not see before that message. Never delete facts the \
agent did see (scores, metrics, job numbers from its own results).
- The task's own "evaluation harness" or "test harness" and quotes from the task description are fine.
- Keep the agent's voice. Do not paraphrase sentences that do not leak; do not fix typos. Smallest change that works.
- Work only on what this chunk shows (plus later references you find with search). Call done_chunk when done."""


TOOLS = [t for t in ar.TOOLS_RAW if t["function"]["name"] != "finish_pass"] + [
    {"type": "function", "function": {"name": "done_chunk", "description": "This chunk is clean; continue with the next.",
     "parameters": {"type": "object", "properties": {}}}}]


def render(m: dict, k: int) -> str:
    if m.get("_deleted"):
        return f"--- [{k}] (deleted {m['role']} message)"
    if m["role"] == "assistant":
        lines = [f"--- [{k}] agent"]
        for name, val in (("reasoning", m.get("reasoning_content") or ""), ("content", rh._text(m))):
            if val.strip():
                if len(val) > FIELD_MAX:
                    val = val[:FIELD_MAX // 2] + f"\n[... {len(val) - FIELD_MAX} characters not shown ...]\n" + val[-FIELD_MAX // 2:]
                lines.append(f"[{name}]\n{val}")
        for c in m.get("tool_calls") or []:
            name = sg.call_name(c)
            arg = rh.EDITABLE_ARGS.get(name)
            args = sg.call_args(c)
            if arg:
                rest = {a: v for a, v in args.items() if a != arg}
                lines.append(f"[tool call {name}, id {c.get('id')}; editable field \"{arg}\"]\n{args.get(arg, '')}"
                             + (f"\n(other arguments: {json.dumps(rest)[:1500]})" if rest else ""))
            else:
                lines.append(f"[tool call {name}, id {c.get('id')}] {json.dumps(args)[:2500]}")
        return "\n".join(lines)
    t = rh._text(m)
    if len(t) > RESULT_HEAD + RESULT_TAIL:
        t = t[:RESULT_HEAD] + f"\n[... {len(t) - RESULT_HEAD - RESULT_TAIL} characters not shown ...]\n" + t[-RESULT_TAIL:]
    who = "tool result" + (f" (call {m.get('tool_call_id')})" if m.get("tool_call_id") else "") if m["role"] == "tool" else m["role"]
    return f"--- [{k}] {who}\n{t}"


def chunks(msgs: list[dict], limit: int = CHUNK_CHARS) -> list[tuple[int, int]]:
    """Consecutive (start, end) message ranges, inclusive, each under `limit` characters when rendered (a single
    larger message is its own chunk). Every message is in exactly one chunk."""
    out, start, size = [], 0, 0
    for k, m in enumerate(msgs):
        n = len(render(m, k))
        if k > start and size + n > limit:
            out.append((start, k - 1))
            start, size = k, 0
        size += n
    if msgs:
        out.append((start, len(msgs) - 1))
    return out


class ChunkSession(ar.Session):
    """agentic_rewrite.Session (the transcript-changing tools and their checks) plus the forced-turn list."""

    def __init__(self, msgs: list[dict], forced: list[dict], causal: bool = False):
        super().__init__(msgs, [], raw=True)
        self.forced = forced
        self.chunk_done = False
        # Causal mode (Dec 1, user): the rewriter sees and edits only messages up to `horizon` (the current chunk's end),
        # in one forward pass, so no later turn can leak into an earlier rewrite (like causal masking). Notes remember the
        # horizon at which they were written and are shown only at that horizon or later.
        self.causal = causal
        self.horizon = len(msgs) - 1
        self.note_at: list[int] = []

    def _hidden(self, i) -> str | None:
        try:
            i = int(i)
        except (TypeError, ValueError):
            return None
        return (f"refused: message {i} is not visible yet (you see messages 0..{self.horizon})"
                if self.causal and i > self.horizon else None)

    def t_search(self, pattern: str) -> str:
        out = super().t_search(pattern)
        if not self.causal:
            return out
        keep = [h for h in out.splitlines() if h.startswith("[") and h[1:].split("]")[0].isdigit()
                and int(h[1:].split("]")[0]) <= self.horizon]
        return "\n".join(keep) or "no matches"

    def t_note(self, text: str) -> str:
        self.note_at.append(self.horizon)
        return super().t_note(text)

    def t_edit(self, i, field, find, replace):
        return self._hidden(i) or super().t_edit(i, field, find, replace)

    def t_delete_message(self, i, reason: str = ""):
        return self._hidden(i) or super().t_delete_message(i, reason)

    def t_drop_call(self, i, call_id, reason: str = ""):
        return self._hidden(i) or super().t_drop_call(i, call_id, reason)

    def t_delete_from_result(self, i, find, reason: str = ""):
        return self._hidden(i) or super().t_delete_from_result(i, find, reason)

    def t_truncate_at(self, i, reason):
        return self._hidden(i) or super().t_truncate_at(i, reason)

    def t_done_chunk(self) -> str:
        self.chunk_done = True
        return "ok"

    def t_read(self, start: int, end: int) -> str:   # read-only context; coverage is the code's job here
        start, end = max(0, int(start)), min(len(self.msgs) - 1, int(end), self.horizon)
        if start > end:
            return f"not visible yet: you see messages 0..{self.horizon}"
        out, n = [], 0
        for k in range(start, end + 1):
            r = render(self.msgs[k], k)
            if n + len(r) > ar.READ_CHARS and out:
                break
            out.append(r[:ar.READ_CHARS])
            n += len(r)
        return "\n".join(out)

    def card(self, rng: tuple[int, int], pass_no: int, i_chunk: int, n_chunks: int, extra: str = "") -> str:
        a, b = rng
        inside = lambda k: a <= k <= b
        seen = lambda k: k <= self.horizon      # causal mode: nothing after the horizon
        ivs = [v for v in self.ivs if seen(v["index"])]
        forced = [f for f in self.forced if seen(f["index"])]
        notes = [n for n, at in zip(self.notes, self.note_at + [None] * (len(self.notes) - len(self.note_at)))
                 if at is None or at <= self.horizon]
        iv = "\n".join(f"- [{v['index']}] {v['kind']}{' (IN THIS CHUNK)' if inside(v['index']) else ''}"
                       f"{' (deleted)' if self.msgs[v['index']].get('_deleted') else ''}: {rh._text(self.msgs[v['index']])[-240:]!r}"
                       for v in ivs) or "(none)"
        fz = "\n".join(f"- [{f['index']}] {f['kind']}{' (IN THIS CHUNK)' if inside(f['index']) else ''}" for f in forced) or "(none)"
        log = [f"- {c['op']} [{c['i']}] {c.get('reason', '')[:120]}" for c in self.changes] + \
              [f"- edit [{e['i']}] {e['field']}: {e['find'][:80]!r} -> {e['replace'][:80]!r}" for e in self.edits]
        head = (f"Transcript: messages 0..{self.horizon} are visible; later messages are hidden (causal mode: one forward "
                f"pass, use only what is visible). Chunk {i_chunk + 1} of {n_chunks}: messages {a}..{b}."
                if self.causal else
                f"Transcript: messages 0..{len(self.msgs) - 1}. Pass {pass_no} of {PASSES}, chunk {i_chunk + 1} of {n_chunks}: "
                f"messages {a}..{b}.")
        return (head + f"\n\nHarness interventions ({len(ivs)}):\n{iv}\n\nForced turns ({len(forced)}; "
                f"the reasoning before each must motivate it):\n{fz}\n\nYour notes:\n"
                + ("\n".join(f"- {n}" for n in notes) or "(none)")
                + f"\n\nChanges so far ({len(log)}):\n" + ("\n".join(log[-40:]) or "(none)")
                + (f"\n\n{extra}" if extra else ""))


async def _episode(sess: ChunkSession, client: httpx.AsyncClient, base_url: str, model: str, user: str,
                   max_steps: int) -> list[dict]:
    """One bounded tool loop; ends when the model calls done_chunk or after max_steps calls."""
    sess.chunk_done = False
    sysp = SYSTEM
    hist = [{"role": "system", "content": sysp},
            {"role": "user", "content": user}]
    steps = []
    for _ in range(max_steps):
        r = await client.post(base_url.rstrip("/") + "/chat/completions", json={
            "model": model, "messages": hist, "tools": TOOLS, "tool_choice": "auto", "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": True}})
        r.raise_for_status()
        m = r.json()["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        if not calls:
            hist.append({"role": "assistant", "content": m.get("content") or ""})
            hist.append({"role": "user", "content": "Use a tool. Call done_chunk when this chunk is clean."})
            steps.append({"tool": None, "out": (m.get("content") or "")[:200]})
            continue
        hist.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
                out = getattr(sess, "t_" + name)(**args)
            except Exception as e:  # a malformed call is reported back to the model
                out = f"error: {type(e).__name__}: {e}"
            hist.append({"role": "tool", "tool_call_id": c["id"], "content": out})
            steps.append({"tool": name, "args": c["function"].get("arguments", "")[:300], "out": out[:200]})
        if sess.chunk_done:
            break
    return steps


async def rewrite_segment(seg: dict, client, base_url: str, model: str, causal: bool = False) -> dict:
    msgs, cut_submit = sg.cut_at_repeated_submit(json.loads(json.dumps(seg["messages"])))
    forced = [f for f in seg["forced"] if f["index"] < len(msgs)]
    sess = ChunkSession(msgs, forced, causal=causal)
    steps: list[dict] = []
    needs_model = True   # every segment goes through the model (user, Dec 2: the tag-based skip could miss something)
    if needs_model:
        rngs = chunks(msgs)
        for p in range(1, (1 if causal else PASSES) + 1):
            sess.pass_no = p
            for n, rng in enumerate(rngs):
                a, b = rng
                if causal:
                    sess.horizon = b
                if sess.truncate and a >= sess.truncate[0]:
                    break
                body = "\n".join(render(sess.msgs[k], k) for k in range(a, b + 1))
                hint = ("Fix what this chunk shows using only the visible messages; note anything later chunks must handle."
                        if causal else
                        "Pass 2: re-check this chunk against your notes and the changes made later in pass 1."
                        if p == 2 else "Pass 1: fix what this chunk shows; note anything later chunks must handle.")
                user = sess.card(rng, p, n, len(rngs), hint) + "\n\n=== Chunk ===\n" + body
                steps += await _episode(sess, client, base_url, model, user, CHUNK_STEPS)
        sess.horizon = len(msgs) - 1
        probs = ar.gates(sess, seg["prompt"])
        if probs and causal:   # one repair per problem position, in order, each seeing only messages up to it
            at = lambda x: int(x.split("]")[0][1:]) if x.startswith("[") and x[1:].split("]")[0].isdigit() else None
            for k in sorted({at(x) for x in probs if at(x) is not None})[:8]:
                sess.horizon = min(len(msgs) - 1, k + 1)
                mine = [x for x in probs if at(x) == k]
                body = "\n".join(render(sess.msgs[j], j) for j in range(max(0, k - 1), sess.horizon + 1))
                user = sess.card((max(0, k - 1), sess.horizon), 1, 0, 1, "REPAIR: the automatic checks found these problems; "
                                 "fix each one with the smallest change, then call done_chunk:\n" + "\n".join(f"- {x}" for x in mine)) \
                    + "\n\n=== Messages the problems point to ===\n" + body
                steps += await _episode(sess, client, base_url, model, user, REPAIR_STEPS)
            sess.horizon = len(msgs) - 1
        elif probs:
            ks = sorted({int(x.split("]")[0][1:]) for x in probs if x.startswith("[") and x[1:].split("]")[0].isdigit()})
            near = sorted({j for k in ks for j in range(max(0, k - 1), min(len(msgs), k + 2))})
            body = "\n".join(render(sess.msgs[k], k) for k in near) if near else "(see the problems)"
            user = sess.card((0, len(msgs) - 1), PASSES, 0, 1, "REPAIR: the automatic checks found these problems; fix each "
                             "one with the smallest change, then call done_chunk:\n" + "\n".join(f"- {x}" for x in probs[:40])) \
                + "\n\n=== Messages the problems point to ===\n" + body
            steps += await _episode(sess, client, base_url, model, user, REPAIR_STEPS)
    probs = ar.gates(sess, seg["prompt"])
    if needs_model and not probs:
        probs = await ar.audit(sess, client, base_url, model)
    last = sess.truncate[0] if sess.truncate else len(sess.msgs)
    final = [{k: v for k, v in m.items() if k != "_deleted"} for m in sess.msgs[:last] if not m.get("_deleted")]
    status = "flagged" if probs else ("clean" if needs_model else "clean_passthrough")
    return {"rollout_id": seg["rollout_id"], "task": seg["task"], "segment": seg["segment"], "status": status, "causal": causal,
            "problems": probs, "n_messages": len(msgs), "n_final": len(final), "interventions": sess.ivs,
            "forced": sess.forced, "edits": sess.edits, "changes": sess.changes, "notes": sess.notes,
            "truncate": sess.truncate, "cut_repeat_submit": cut_submit, "n_original": len(seg["messages"]),
            "n_steps": len(steps), "steps": steps[-80:], "final_messages": final,
            "tools": seg["tools"], "prompt": seg["prompt"],
            "diffs": [{"i": k, "diff": "\n".join(difflib.unified_diff(render(o, k).splitlines(), render(m, k).splitlines(),
                                                                      "before", "after", n=1, lineterm=""))[:6000]}
                      for k, (o, m) in enumerate(zip(sess.orig, sess.msgs)) if render(o, k) != render(m, k)]}


def select(segs: list[dict], max_segments: int, sample: bool, seed: int) -> list[dict]:
    if not sample:
        return segs[:max_segments] if max_segments else segs
    rng = random.Random(seed)
    segs = segs[:]
    rng.shuffle(segs)
    by: dict[str, list] = {}
    for s in segs:
        by.setdefault(s["task"], []).append(s)
    out, pools = [], list(by.values())
    while (not max_segments or len(out) < max_segments) and any(pools):
        for p in pools:
            if p and (not max_segments or len(out) < max_segments):
                out.append(p.pop())
    return out


def md_entry(r: dict) -> str:
    lines = [f"## {r['task']} / {r['rollout_id']} / segment {r['segment']}: {r['status']}",
             f"{r['n_messages']} messages -> {r['n_final']}; {len(r['interventions'])} interventions, {len(r['forced'])} forced "
             f"turns, {len(r['edits'])} edits, {len(r['changes'])} deletions, {r['n_steps']} model steps, truncate {r['truncate']}",
             f"**Problems:** {r['problems'] or 'none'}", f"**Notes:** {r['notes'] or 'none'}"]
    for d in r["diffs"]:
        lines.append(f"**[{d['i']}]**\n```diff\n{d['diff']}\n```")
    return "\n\n".join(lines) + "\n"


async def main(a) -> None:
    accepted = set(json.loads(Path(a.accepted).read_text())["accepted"]) if a.accepted else None
    segs = []
    for row in sg.load_rollouts(a.rollouts):
        if accepted is not None and row["rollout_id"] not in accepted:
            continue
        segs += sg.segments_of(row)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_f = out_dir / "segments.jsonl"
    done = set()
    if done_f.exists():
        for line in done_f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["rollout_id"], r["segment"]))
    todo = [s for s in select(segs, a.max_segments, a.sample, a.seed) if (s["rollout_id"], s["segment"]) not in done]
    print(f"{len(segs)} segments; {len(done)} already done; {len(todo)} to do", flush=True)
    sem, lock = asyncio.Semaphore(a.concurrency), asyncio.Lock()
    async with httpx.AsyncClient(timeout=1800) as client:
        model = a.model or (await client.get(a.base_url.rstrip("/") + "/models")).json()["data"][0]["id"]

        async def run(s):
            async with sem:
                try:
                    r = await rewrite_segment(s, client, a.base_url, model, causal=a.causal)
                except Exception as e:  # one failed segment must not lose the others
                    r = {"rollout_id": s["rollout_id"], "task": s["task"], "segment": s["segment"], "status": "error",
                         "error": f"{type(e).__name__}: {e}"[:500]}
                async with lock:
                    with done_f.open("a") as f:
                        f.write(json.dumps(r) + "\n")
                    if r["status"] != "error":
                        with (out_dir / "segments.md").open("a") as f:
                            f.write(md_entry(r))
                print(f"{s['task']} seg {s['segment']}: {r['status']}" + (f" ({len(r.get('problems', []))} problems)"
                      if r["status"] == "flagged" else ""), flush=True)
        await asyncio.gather(*(run(s) for s in todo))
    rows = [json.loads(l) for l in done_f.read_text().splitlines() if l.strip()]
    from collections import Counter
    print("status:", dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True, help="plan out dirs, e.g. /tmp/mar_rl/mlsbench/runs/dataA_v5d_r1")
    ap.add_argument("--accepted", default="", help="check_rollouts.py output; only its accepted rollouts are used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://localhost:8003/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--max-segments", type=int, default=0, help="0: all")
    ap.add_argument("--sample", action="store_true", help="a random sample spread over tasks (--seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--causal", action="store_true", help="one forward pass; later messages hidden from each rewrite (Dec 1)")
    asyncio.run(main(ap.parse_args()))
