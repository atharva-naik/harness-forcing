"""Agentic transcript cleaning for harness distillation (user, Nov 21).

Stage 1 (rule-based, rewrite_harness.py): delete every harness intervention from a context segment. Status lines go
from observations; refused or intercepted calls go with their answers (the whole turn if it made only that call);
continuations after a text-only reply go with that reply.

Stage 2 (this file): the policy model, as an agent with tools, edits the agent's own words so that nothing refers to
what was deleted, over the whole segment:
  read(start, end)            read messages (each read is logged; coverage is checked programmatically)
  search(pattern)             find mentions anywhere in the segment
  edit(i, field, find, replace)   field: reasoning | content | a free-text argument (flush summary, reflect note,
                              experiment purpose); tool calls and observations cannot be edited
  note(text)                  a memory of issues found, kept across the whole job
  truncate_at(i, reason)      cut the segment before message i, when the agent acted on information only the harness
                              gave it (no edit can hide that)
  finish_pass()               refused until every message was read in this pass; two passes are required
The agent's own context stays bounded: a state card (the deletion log, its notes, coverage) plus its last steps.

Stage 3: programmatic gates on the result: leaks and rule echoes (also in unedited turns), numbers and job ids the
agent writes must appear in what it could see before, no deletion of numbers it had seen, structure (empty headings,
dangling connectives, duplicated lines), an edit budget, and a "does this imply a supervisor?" audit. A segment that
fails a gate is excluded.

    python agentic_rewrite.py --traces <glob> --base-url http://localhost:8002/v1 --out <dir> [--max-segments 4]
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import glob
import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rewrite_harness as rh  # noqa: E402

PASSES = 2
READ_CHARS = 16000          # per read call
KEEP_STEPS = 24             # the rewriter's own recent steps kept in its context
MAX_STEPS = 900
EDIT_BUDGET = 0.35          # changed characters (summed over all edits of a field) above this share are refused
EDIT_MIN_CHARS = 120        # ... but small fields may always change this many
TASK_HARNESS_OK = re.compile(r"(?:evaluation|test|eval|testing|scoring|benchmark)[ -]harness|harness (?:code|script|evaluation)", re.I)
RULE_ECHO = re.compile(r"\b(?:keep|continue) improving\b|identical to (?:a )?previous evaluation|\bwould be redundant\b|"
                       r"ensure the evaluation runs|[\"“]substantively different[\"”]|not allowed to submit|"
                       r"\bsubmission (?:criteria|gate)\b", re.I)
NUM = re.compile(r"\b\d+h(?: \d{1,2}m)?\b|\b\d+(?:\.\d+)?\s?(?:m|min|mins|minutes|h|hours|s|sec)\b|\b\d+\.\d+\b|"
                 r"\b\d{2,}\b|\bjob \d+\b", re.I)
SKIP_NUM = re.compile(r"^(?:19|20)\d\d$")  # years etc.


# ----------------------------------------------------------------------------- stage 1: structural deletions

def clean_segment(chain: list[dict]) -> tuple[list[dict], list[dict]]:
    """The segment with every intervention removed, and the deletion log (what was removed, near which message)."""
    ivs = rh.interventions(chain)
    drop, drop_calls, obs = set(), {}, {}
    log = []
    for iv in ivs:
        p = rh.plan(chain, iv)
        drop.update(p["removed"])
        if p.get("drop_call"):
            drop_calls.setdefault(p["drop_call"][0], set()).add(p["drop_call"][1])
        if p["observation"] is not None:
            obs[p["index"]] = p["observation"]
        log.append({"orig_index": iv["index"], "kind": iv["kind"], "harness_text": rh._text(chain[iv["index"]])[-1500:],
                    "removed_turn": next((rh._turn_text(chain[j])[-1200:] for j in p["removed"]
                                          if chain[j]["role"] == "assistant"), None)})
    out, orig = [], []
    for j, m in enumerate(chain):
        if j in drop:
            continue
        m = dict(m)
        if j in obs:
            m["content"] = obs[j]
        if j in drop_calls:
            m["tool_calls"] = [c for c in m.get("tool_calls") or [] if c.get("id") not in drop_calls[j]]
        out.append(m)
        orig.append(j)
    pos = {o: k for k, o in enumerate(orig)}
    for e in log:   # where in the cleaned segment the deletion was (the first kept message after it)
        e["near"] = next((pos[o] for o in sorted(pos) if o > e["orig_index"]), len(out))
    return out, log


# ----------------------------------------------------------------------------- stage 2: the agent

SYSTEM = """You are cleaning an AI research agent's transcript for supervised fine-tuning. During data collection a \
supervising harness inserted messages (status lines, refusals, an intercepted submit, requests to restart). Those \
messages have ALREADY been deleted; the deletion log lists what they said and where they were. Your job: make the \
agent's own words consistent with a transcript in which they never existed, with the smallest possible edits.

Rules:
- The agent must never refer to, quote, paraphrase, or depend on a deleted message, a rule it was told, a reviewer, a \
supervisor, a refusal, or a submission that no longer exists. Restating a rule in the agent's voice is a leak.
- The agent's actions (tool calls) and the observations it received are fixed. Its reasoning must still lead to them.
- Never write a number, score, time or job id that the agent could not see before that message. Never delete facts the \
agent did see (scores, metrics, job numbers from its own results).
- "The evaluation harness" or "test harness" of the task itself is fine; quotes from the task description are fine.
- Keep the agent's voice. No paraphrasing of sentences that do not leak; no typo fixes.
- If the agent clearly acted on information that only a deleted message gave it (e.g. "it says my code is identical to \
job 3" leading to a decision), no edit can hide that: call truncate_at at the first such message.
- Work through the whole transcript in order with read; use search to find later mentions; keep notes of recurring \
problems (e.g. "the agent calls the judge 'the reviewer'"). You must read every message in each of two passes; the \
second pass re-checks everything with your notes. Call finish_pass at the end of each pass."""

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read messages start..end (inclusive) of the transcript.",
     "parameters": {"type": "object", "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}}, "required": ["start", "end"]}}},
    {"type": "function", "function": {"name": "search", "description": "Regex search over the agent's reasoning, text and tool results; returns message numbers and snippets.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Replace one exact span in an agent message. field: reasoning, content, or the name of a free-text argument (summary, note, purpose) of one of its tool calls.",
     "parameters": {"type": "object", "properties": {"i": {"type": "integer"}, "field": {"type": "string"}, "find": {"type": "string"}, "replace": {"type": "string"}}, "required": ["i", "field", "find", "replace"]}}},
    {"type": "function", "function": {"name": "note", "description": "Add a note to your memory of issues (kept for the whole job).",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "truncate_at", "description": "Cut the transcript before message i (keep 0..i-1).",
     "parameters": {"type": "object", "properties": {"i": {"type": "integer"}, "reason": {"type": "string"}}, "required": ["i", "reason"]}}},
    {"type": "function", "function": {"name": "finish_pass", "description": "End the current pass (refused unless every message was read in it).",
     "parameters": {"type": "object", "properties": {}}}},
]


SYSTEM_RAW = """You are cleaning an AI research agent's transcript for supervised fine-tuning. During data collection a \
supervising harness steered the agent: it inserted messages and lines (marked [harness], continuation messages after the \
agent ended a turn without a tool call, "Submission recorded" answers to submits that did not end the session, "Queued" \
notices when an evaluation waited for a forecast) and it made the agent call some tools at chosen moments. Everything is \
still in the transcript; the card lists where the harness intervened. Your job: turn it into a transcript in which the \
harness never existed and every decision reads as the agent's own, with the smallest possible changes.

Tools that change the transcript:
- delete_message(i): remove a message the harness inserted (e.g. a continuation message), or an agent turn that only \
responded to the harness (e.g. a text-only reply that a continuation followed, or a turn whose only call was answered \
"Submission recorded" or "Queued"); deleting an agent turn also deletes the results of its calls.
- drop_call(i, call_id): remove one tool call of an agent turn and its result, when the turn also made other calls.
- delete_from_result(i, find): delete harness text from a tool result (deletion only; observations are otherwise fixed).
- edit(i, field, find, replace): edit the agent's own words (reasoning, content, or a free-text argument).
- truncate_at(i): cut the transcript before message i, when the agent acted on information only the harness gave it.

Rules:
- The agent must never refer to, quote, paraphrase, or depend on harness text, a rule it was told, a reviewer, a \
supervisor, a refusal, or a submission that did not happen. Restating a rule in the agent's voice is a leak.
- The agent's remaining actions and the observations it received are fixed. Its reasoning must still lead to them.
- Never write a number, score, time or job id that the agent could not see before that message. Never delete facts the \
agent did see (scores, metrics, job numbers from its own results).
- "The evaluation harness" or "test harness" of the task itself is fine; quotes from the task description are fine.
- Keep the agent's voice. No paraphrasing of sentences that do not leak; no typo fixes.
- Work through the whole transcript in order with read; use search to find later mentions; keep notes of recurring \
problems. You must read every message in each of two passes; the second pass re-checks everything with your notes. \
Call finish_pass at the end of each pass."""

TOOLS_RAW = [t for t in TOOLS] + [
    {"type": "function", "function": {"name": "delete_message", "description": "Delete message i (a harness message, or an agent turn that only responded to the harness, with its call results).",
     "parameters": {"type": "object", "properties": {"i": {"type": "integer"}, "reason": {"type": "string"}}, "required": ["i", "reason"]}}},
    {"type": "function", "function": {"name": "drop_call", "description": "Remove one tool call (by id) from agent turn i, and its result.",
     "parameters": {"type": "object", "properties": {"i": {"type": "integer"}, "call_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["i", "call_id", "reason"]}}},
    {"type": "function", "function": {"name": "delete_from_result", "description": "Delete one exact span of harness text from tool result i (deletion only).",
     "parameters": {"type": "object", "properties": {"i": {"type": "integer"}, "find": {"type": "string"}, "reason": {"type": "string"}}, "required": ["i", "find", "reason"]}}},
]
OBS_DELETE_MAX = 2500       # characters one delete_from_result may remove


def _render(m: dict, k: int) -> str:
    if m.get("_deleted"):
        return f"--- [{k}] (deleted {m['role']} message)"
    if m["role"] == "assistant":
        return rh._turn_text(m, k).replace(f"--- agent turn {k}", f"--- [{k}] agent", 1)
    return f"--- [{k}] {m['role']}\n" + rh._text(m)[-4000:]


class Session:
    def __init__(self, msgs: list[dict], log: list[dict], raw: bool = False):
        self.msgs, self.log, self.raw = msgs, log, raw
        self.ivs = rh.interventions(msgs) if raw else []
        self.changes: list[dict] = []   # raw mode: deletions and dropped calls
        self.orig = json.loads(json.dumps(msgs))
        self.notes: list[str] = []
        self.pass_no, self.read = 1, set()
        self.truncate: tuple[int, str] | None = None
        self.edits: list[dict] = []
        self.done = False

    # tools
    def t_read(self, start: int, end: int) -> str:
        start, end = max(0, int(start)), min(len(self.msgs) - 1, int(end))
        out, n, last = [], 0, start - 1
        for k in range(start, end + 1):
            r = _render(self.msgs[k], k)
            if n + len(r) > READ_CHARS and out:
                break
            out.append(r[:READ_CHARS])
            n += len(r)
            self.read.add(k)
            last = k
        return "\n".join(out) + f"\n(read {start}..{last}; transcript has {len(self.msgs)} messages)"

    def t_search(self, pattern: str) -> str:
        try:
            rx = re.compile(pattern, re.I)
        except re.error as e:
            return f"bad pattern: {e}"
        hits = []
        for k, m in enumerate(self.msgs):
            txt = (m.get("reasoning_content") or "") + "\n" + rh._text(m)
            for mt in rx.finditer(txt):
                hits.append(f"[{k}] ...{txt[max(0, mt.start() - 80):mt.end() + 80]}...".replace("\n", " "))
                break
            if len(hits) >= 25:
                break
        return "\n".join(hits) or "no matches"

    def _results_of(self, i: int, ids: set) -> list[int]:
        return [k for k in range(i + 1, len(self.msgs)) if self.msgs[k]["role"] == "tool"
                and self.msgs[k].get("tool_call_id") in ids]

    def t_delete_message(self, i: int, reason: str = "") -> str:
        i = int(i)
        if not (0 <= i < len(self.msgs)) or self.msgs[i].get("_deleted"):
            return "refused: bad index or already deleted"
        m = self.msgs[i]
        if m["role"] == "system" or (m["role"] == "user" and not any(x["role"] == "user" for x in self.msgs[:i])):
            return "refused: the system prompt and the task message stay"
        if m["role"] == "tool":
            return "refused: delete the agent turn that made the call, or drop_call, instead of its result alone"
        gone = [i]
        if m["role"] == "assistant":
            gone += self._results_of(i, {c.get("id") for c in m.get("tool_calls") or []})
        for k in gone:
            self.msgs[k]["_deleted"] = True
        self.changes.append({"op": "delete", "i": i, "also": gone[1:], "reason": str(reason)[:200], "pass": self.pass_no})
        return f"ok: deleted {gone}"

    def t_drop_call(self, i: int, call_id: str, reason: str = "") -> str:
        i = int(i)
        if not (0 <= i < len(self.msgs)) or self.msgs[i]["role"] != "assistant" or self.msgs[i].get("_deleted"):
            return "refused: not an agent turn"
        calls = self.msgs[i].get("tool_calls") or []
        if not any(c.get("id") == call_id for c in calls):
            return f"refused: no call {call_id!r} in turn {i} (ids: {[c.get('id') for c in calls]})"
        if len(calls) == 1:
            return "refused: it is the turn's only call; delete_message the turn instead (or keep it)"
        self.msgs[i]["tool_calls"] = [c for c in calls if c.get("id") != call_id]
        gone = self._results_of(i, {call_id})
        for k in gone:
            self.msgs[k]["_deleted"] = True
        self.changes.append({"op": "drop_call", "i": i, "call_id": call_id, "also": gone, "reason": str(reason)[:200],
                             "pass": self.pass_no})
        return f"ok: dropped the call and its result {gone}"

    def t_delete_from_result(self, i: int, find: str, reason: str = "") -> str:
        i = int(i)
        if not (0 <= i < len(self.msgs)) or self.msgs[i]["role"] not in ("tool", "user") or self.msgs[i].get("_deleted"):
            return "refused: only tool results (or harness messages) can lose text this way"
        src = rh._text(self.msgs[i])
        if not find or src.count(find) != 1:
            return f"refused: the find text occurs {src.count(find) if find else 0} times (must be exactly once)"
        if len(find) > OBS_DELETE_MAX:
            return f"refused: at most {OBS_DELETE_MAX} characters per deletion"
        self.msgs[i]["content"] = src.replace(find, "")
        self.changes.append({"op": "delete_from_result", "i": i, "find": find[:500], "reason": str(reason)[:200],
                             "pass": self.pass_no})
        return "ok"

    def t_edit(self, i: int, field: str, find: str, replace: str) -> str:
        i = int(i)
        if not (0 <= i < len(self.msgs)) or self.msgs[i]["role"] != "assistant" or self.msgs[i].get("_deleted"):
            return "refused: only agent messages can be edited"
        m = self.msgs[i]
        if field in ("reasoning", "content"):
            key = "reasoning_content" if field == "reasoning" else "content"
            src = m.get(key) or ""
            if not find or src.count(find) != 1:
                return f"refused: the find text occurs {src.count(find) if find else 0} times in {field} (must be exactly once)"
            new = src.replace(find, replace)
            old0 = self.orig[i].get(key) or ""
            ops = difflib.SequenceMatcher(None, old0, new, autojunk=False).get_opcodes()
            changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")
            if changed > max(EDIT_MIN_CHARS, EDIT_BUDGET * len(old0)):
                return (f"refused: this would change {changed} characters of the message (budget "
                        f"{int(max(EDIT_MIN_CHARS, EDIT_BUDGET * len(old0)))}); edit only what leaks")
            m[key] = new
        else:
            ok = False
            for c in m.get("tool_calls") or []:
                if rh.EDITABLE_ARGS.get(c.get("name")) != field:
                    continue
                args = json.loads(c.get("arguments") or "{}")
                val = str(args.get(field, ""))
                if find and val.count(find) == 1:
                    args[field] = val.replace(find, replace)
                    c["arguments"] = json.dumps(args)
                    ok = True
            if not ok:
                return f"refused: no editable argument {field!r} containing the find text exactly once"
        self.edits.append({"i": i, "field": field, "find": find, "replace": replace, "pass": self.pass_no})
        return "ok"

    def t_note(self, text: str) -> str:
        self.notes.append(str(text)[:400])
        return "noted"

    def t_truncate_at(self, i: int, reason: str) -> str:
        i = int(i)
        if not (1 <= i < len(self.msgs)):
            return "refused: bad index"
        if self.truncate is None or i < self.truncate[0]:
            self.truncate = (i, str(reason)[:300])
        return f"ok: the transcript will be cut before message {self.truncate[0]}"

    def t_finish_pass(self) -> str:
        last = self.truncate[0] if self.truncate else len(self.msgs)
        missing = [k for k in range(last) if k not in self.read]
        if missing:
            return f"refused: {len(missing)} messages not read in pass {self.pass_no} (first unread: {missing[:10]})"
        if self.pass_no >= PASSES:
            self.done = True
            return "done"
        self.pass_no, self.read = self.pass_no + 1, set()
        return f"pass {self.pass_no - 1} finished; start pass {self.pass_no} from message 0 with your notes"

    def card(self) -> str:
        last = self.truncate[0] if self.truncate else len(self.msgs)
        unread = [k for k in range(last) if k not in self.read]
        if self.raw:
            iv = "\n".join(f"- [{v['index']}] {v['kind']}: {rh._text(self.msgs[v['index']])[-300:]!r}"
                            + (" (deleted)" if self.msgs[v["index"]].get("_deleted") else "") for v in self.ivs) or "(none)"
            return (f"Harness interventions in this transcript ({len(self.ivs)}):\n{iv}\n\nYour notes:\n"
                    + ("\n".join(f"- {n}" for n in self.notes) or "(none)")
                    + f"\n\nPass {self.pass_no} of {PASSES}. Messages 0..{len(self.msgs) - 1}. Unread in this pass: {len(unread)}"
                    + (f" (next unread: {unread[0]})" if unread else "")
                    + f". Edits so far: {len(self.edits)}; deletions/dropped calls: {len(self.changes)}."
                    + (f" Truncation set before message {self.truncate[0]}." if self.truncate else ""))
        dl = "\n".join(f"- before message {e['near']}: {e['kind']}: {e['harness_text'][:500]!r}"
                       + (f"\n  (also deleted: the agent's turn {e['removed_turn'][:300]!r})" if e.get("removed_turn") else "")
                       for e in self.log) or "(none)"
        return (f"Deletion log ({len(self.log)} harness interventions removed):\n{dl}\n\nYour notes:\n"
                + ("\n".join(f"- {n}" for n in self.notes) or "(none)")
                + f"\n\nPass {self.pass_no} of {PASSES}. Messages 0..{len(self.msgs) - 1}. Unread in this pass: {len(unread)}"
                + (f" (next unread: {unread[0]})" if unread else "") + f". Edits so far: {len(self.edits)}."
                + (f" Truncation set before message {self.truncate[0]}." if self.truncate else ""))


async def run_agent(sess: Session, client: httpx.AsyncClient, base_url: str, model: str) -> list[dict]:
    hist: list[dict] = []
    steps = []
    for step in range(MAX_STEPS):
        if sess.done:
            break
        msgs = [{"role": "system", "content": SYSTEM_RAW if sess.raw else SYSTEM},
                {"role": "user", "content": sess.card()}] + hist[-KEEP_STEPS:]
        r = await client.post(base_url.rstrip("/") + "/chat/completions", json={
            "model": model, "messages": msgs, "tools": TOOLS_RAW if sess.raw else TOOLS, "tool_choice": "required",
            "max_tokens": 2000,
            "temperature": 0.3, "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        m = r.json()["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        if not calls:
            hist.append({"role": "assistant", "content": m.get("content") or ""})
            hist.append({"role": "user", "content": "Use a tool."})
            continue
        hist.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        for c in calls:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
                out = getattr(sess, "t_" + c["function"]["name"])(**args)
            except Exception as e:  # a malformed call is the agent's problem, reported back
                out = f"error: {type(e).__name__}: {e}"
            hist.append({"role": "tool", "tool_call_id": c["id"], "content": out})
            steps.append({"tool": c["function"]["name"], "args": c["function"].get("arguments", "")[:300], "out": out[:200]})
    return steps


# ----------------------------------------------------------------------------- stage 3: gates

def _visible_numbers(msgs: list[dict], upto: int, task: str) -> set[str]:
    txt = task + "\n" + "\n".join(((m.get("reasoning_content") or "") + "\n" + rh._text(m)) for m in msgs[:upto]
                                   if not m.get("_deleted"))
    return {x.lower() for x in NUM.findall(txt)}


def gates(sess: Session, task_text: str) -> list[str]:
    problems = []
    last = sess.truncate[0] if sess.truncate else len(sess.msgs)
    if sess.raw:   # nothing the harness wrote may remain (checked, not removed)
        kept = [m for m in sess.msgs[:last] if not m.get("_deleted")]
        for v in rh.interventions(kept):
            problems.append(f"harness text left ({v['kind']}): {rh._text(kept[v['index']])[-160:]!r}")
    for k in range(last):
        m, o = sess.msgs[k], sess.orig[k]
        if m["role"] != "assistant" or m.get("_deleted"):
            continue
        fields = [("reasoning_content", m.get("reasoning_content") or "", o.get("reasoning_content") or ""),
                  ("content", rh._text(m), rh._text(o))]
        for c, oc in zip(m.get("tool_calls") or [], o.get("tool_calls") or []):
            if rh.EDITABLE_ARGS.get(c.get("name")):
                fields.append((f"{c.get('name')} args", str(c.get("arguments")), str(oc.get("arguments"))))
        for name, new, old in fields:
            for hit in set(rh.LEAK.findall(new)):
                ctx = new[max(0, new.find(hit) - 30):new.find(hit) + len(hit) + 30]
                if not TASK_HARNESS_OK.search(ctx) and hit not in task_text:
                    problems.append(f"[{k}] leak in {name}: {hit!r}")
            for hit in set(RULE_ECHO.findall(new)):
                problems.append(f"[{k}] rule echo in {name}: {hit!r}")
            if new != old:
                vis = _visible_numbers(sess.msgs, k, task_text) | {x.lower() for x in NUM.findall(old)}
                added = {x.lower() for x in NUM.findall(new)} - {x.lower() for x in NUM.findall(old)}
                for x in sorted(added):
                    if x not in vis and not SKIP_NUM.match(x):
                        problems.append(f"[{k}] number not visible before: {x!r} in {name}")
                lost = {x.lower() for x in NUM.findall(old)} - {x.lower() for x in NUM.findall(new)}
                seen_before = _visible_numbers(sess.orig, k, task_text)
                for x in sorted(lost & seen_before):
                    problems.append(f"[{k}] deleted a number the agent had seen: {x!r} in {name}")
                for line in {l.strip() for l in new.splitlines() if len(l.strip()) >= 40}:
                    if new.count(line) > max(1, old.count(line)):
                        problems.append(f"[{k}] duplicated line in {name}: {line[:60]!r}")
                lines = [l.rstrip() for l in new.splitlines()]
                for a, b in zip(lines, lines[1:] + [""]):
                    if a.endswith(":") and not b.strip() and a not in old:
                        problems.append(f"[{k}] empty heading/list intro in {name}: {a[-60:]!r}")
                if re.search(r"(?:^|\n)\s*(?:So|Thus|Therefore|Hence)[,.]?\s*(?:\n|$)", new) and not re.search(
                        r"(?:^|\n)\s*(?:So|Thus|Therefore|Hence)[,.]?\s*(?:\n|$)", old):
                    problems.append(f"[{k}] dangling connective in {name}")
    return problems


AUDIT = """Do any of these agent messages quote, depend on, or imply an outside supervisor, a rule the agent was told \
(about submitting, restarting or re-evaluating), a refusal, a reviewer, or a message the agent never received? The \
task's own evaluation harness and quotes from the task description are fine. Answer with one JSON object: \
{"implies_supervisor": true|false, "message": <number or null>, "quote": "<text or empty>"}

"""


async def audit(sess: Session, client, base_url, model) -> list[str]:
    last = sess.truncate[0] if sess.truncate else len(sess.msgs)
    edited = sorted({e["i"] for e in sess.edits if e["i"] < last})
    near = sorted({e["near"] for e in sess.log if e["near"] < last} | {v["index"] for v in sess.ivs if v["index"] < last})
    ks = sorted(set(edited) | {k for n in near for k in range(n, min(last, n + 3))
                               if sess.msgs[k]["role"] == "assistant" and not sess.msgs[k].get("_deleted")})
    probs = []
    for chunk in [ks[x:x + 6] for x in range(0, len(ks), 6)]:
        txt = "\n".join(_render(sess.msgs[k], k) for k in chunk)[-24000:]
        r = await client.post(base_url.rstrip("/") + "/chat/completions", json={
            "model": model, "messages": [{"role": "user", "content": AUDIT + txt}], "max_tokens": 400, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}})
        a = rh.parse(r.json()["choices"][0]["message"].get("content") or "")
        if a and a.get("implies_supervisor"):
            probs.append(f"[{a.get('message')}] audit: {str(a.get('quote'))[:200]!r}")
    return probs


# ----------------------------------------------------------------------------- driver

async def _one(task, prompt, ch, client, a, model):
    if a.raw:
        msgs, log = json.loads(json.dumps(ch)), []
    else:
        msgs, log = clean_segment(ch)
    sess = Session(msgs, log, raw=a.raw)
    steps = await run_agent(sess, client, a.base_url, model)
    probs = gates(sess, prompt) + (await audit(sess, client, a.base_url, model))
    status = "unfinished" if not sess.done else ("flagged" if probs else "clean")
    last = sess.truncate[0] if sess.truncate else len(sess.msgs)
    final = [{k: v for k, v in m.items() if k != "_deleted"} for m in sess.msgs[:last] if not m.get("_deleted")]
    print(f"{task}: {status}, {len(msgs)} msgs, {len(sess.ivs) or len(log)} interventions, {len(sess.edits)} edits, "
          f"{len(sess.changes)} deletions, {len(steps)} steps, truncate {sess.truncate}, {len(probs)} problems", flush=True)
    return {"task": task, "status": status, "raw": a.raw, "n_messages": len(msgs), "n_interventions": len(sess.ivs) or len(log),
            "truncate": sess.truncate, "edits": sess.edits, "changes": sess.changes, "notes": sess.notes, "problems": probs,
            "n_steps": len(steps), "steps": steps[-60:], "log": log, "interventions": sess.ivs,
            "before": [_render(m, k) for k, m in enumerate(sess.orig)],
            "after": [_render(m, k) for k, m in enumerate(sess.msgs)], "final_messages": final}


async def main(a) -> None:
    import random
    segs = []
    for f in sorted(glob.glob(a.traces)):
        for line in rh._read(f).splitlines():
            if not line.strip():
                continue
            for t in json.loads(line).get("traces", []):
                task = t["task"]["data"]["problem"]["task"]
                prompt = t["task"]["data"].get("prompt", "")
                for ch in rh.chains(t):
                    if rh.interventions(ch):
                        segs.append((task, prompt, ch))
    print(f"{len(segs)} segments with interventions")
    if a.shortest:
        segs = sorted(segs, key=lambda s: len(s[2]))[: a.max_segments]
    elif a.sample:   # a random sample, spread over tasks (round robin over a shuffled order)
        rng = random.Random(a.seed)
        rng.shuffle(segs)
        by = {}
        for s_ in segs:
            by.setdefault(s_[0], []).append(s_)
        segs, pools = [], list(by.values())
        while len(segs) < a.max_segments and any(pools):
            for p in pools:
                if p and len(segs) < a.max_segments:
                    segs.append(p.pop())
    else:
        segs = segs[: a.max_segments]
    sem = asyncio.Semaphore(a.concurrency)
    async with httpx.AsyncClient(timeout=900) as client:
        model = a.model or (await client.get(a.base_url.rstrip("/") + "/models")).json()["data"][0]["id"]

        async def run(x):
            async with sem:
                try:
                    return await _one(*x, client, a, model)
                except Exception as e:  # one failed segment should not lose the others
                    print(f"{x[0]}: ERROR {type(e).__name__}: {e}", flush=True)
                    return {"task": x[0], "status": "error", "error": f"{type(e).__name__}: {e}"[:500]}
        out = await asyncio.gather(*(run(x) for x in segs))
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "segments.json").write_text(json.dumps(out, indent=1))
    md = [f"# Agentic rewrite ({'raw transcripts' if a.raw else 'after rule-based deletion'})\n"]
    for n, r in enumerate(out, 1):
        if r.get("status") == "error":
            md.append(f"## {n}. {r['task']}: ERROR {r.get('error')}\n")
            continue
        md.append(f"## {n}. {r['task']}: {r['status']} ({r['n_messages']} messages, {r['n_interventions']} interventions, "
                  f"{len(r['edits'])} edits, {len(r['changes'])} deletions, {r['n_steps']} steps)\n")
        md.append("**Interventions:**\n" + "\n".join(f"- [{v['index']}] {v['kind']}" for v in r["interventions"]))
        md.append("\n**Deletions:**\n" + "\n".join(f"- {c['op']} [{c['i']}] {c.get('find', '')[:200]!r} ({c['reason']})"
                                                  for c in r["changes"]))
        md.append(f"\n**Truncate:** {r['truncate']}\n\n**Notes:** {r['notes']}\n\n**Gate problems:** {r['problems'] or 'none'}\n")
        for k, (b, af) in enumerate(zip(r["before"], r["after"])):
            if b != af:
                diff = "\n".join(difflib.unified_diff(b.splitlines(), af.splitlines(), "before", "after", n=1, lineterm=""))
                md.append(f"**[{k}] changed:**\n```diff\n{diff[:5000]}\n```\n")
    (d / "segments.md").write_text("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--base-url", default="http://localhost:8002/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-segments", type=int, default=4)
    ap.add_argument("--shortest", action="store_true", help="take the shortest segments (quick tests)")
    ap.add_argument("--raw", action="store_true", help="user, Nov 22: no rule-based deletion; the rewriter gets the raw "
                    "transcript and deletes harness messages itself (delete_message, drop_call, delete_from_result)")
    ap.add_argument("--sample", action="store_true", help="a random sample spread over tasks (--seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=6)
    asyncio.run(main(ap.parse_args()))
