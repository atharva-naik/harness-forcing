"""Harness-message removal for harness distillation (user, Nov 21): proof of concept.

A Harness Forcing rollout contains messages the plain harness never sends: status lines, refused calls
(an early submit, a re-evaluation of an unchanged workspace), plateau flush requests, continuations after
a text-only reply. Before the rollout becomes SFT data, those must go, and the agent's later turns must not
refer to them. Structural removal is rule-based (which messages and calls disappear); repairing the agent's
narration is done by the policy model itself, as a rewriter outside the trajectory.

The rewriter returns only find/replace edits on the *reasoning and text* of the agent turns that follow an
intervention. Tool calls are copied from the original and never edited, so every observation the
environment returned stays valid: the trajectory remains one that really happened, with its narration
repaired. Each edit's `find` must occur exactly once in its field.

    python rewrite_harness.py --traces <glob> --base-url http://localhost:8002/v1 --out <dir> [--max-per-type 6]
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import glob
import json
import random
import re
from pathlib import Path

import httpx

TAG = "[harness]"
LEAK = re.compile(r"\[harness\]|\bharness\b|\breviewer\b|\bsupervisor\b|\brefused\b|\brefusal\b|\brejected\b|"
                  r"not (?:yet )?accepted|submission criteria|\bthe criteria (?:require|for submitting)|\ballowed (?:restarts?|to submit)\b|submit gate|\bthe gate\b|"
                  r"forced (?:restart|flush)|plateau rule|working schedule|submission attempt|\brequired (?:number|evaluations)\b|"
                  r"submission (?:is |was )?recorded|replace (?:this|my) submission|session continues|"
                  r"my (?:earlier |previous |recorded )?submission", re.I)
# later turns that may still refer to a deleted message (pulled into the edit window)
LATER_REF = re.compile(r"submi(?:t|ssion)|recorded|session continues|harness|reviewer|refus|not (?:yet )?accepted|"
                       r"identical to (?:the one|job)|plateau", re.I)
LATER_TURNS, LATER_MAX = 20, 3
EDITABLE_ARGS = {"flush": "summary", "reflect": "note", "run_experiment": "purpose"}   # free-text arguments
CONTEXT_TURNS = 2     # agent turns shown before the intervention
FOLLOW_TURNS = 2      # agent turns after it that may be edited
FIELD_CHARS = 6000    # per reasoning/content field shown (the rewriter must see what it edits)


# ----------------------------------------------------------------------------- trace reading

def _read(path: str) -> str:
    raw = open(path, "rb").read()
    if not path.endswith(".zst"):
        return raw.decode()
    for mod in ("compression.zstd", "backports.zstd"):
        try:
            return __import__(mod, fromlist=["x"]).decompress(raw).decode()
        except ImportError:
            pass
    import zstandard
    return zstandard.ZstdDecompressor().stream_reader(__import__("io").BytesIO(raw)).read().decode()


def chains(trace: dict) -> list[list[dict]]:
    """Every maximal message chain (root to a model call's node): one per context segment, so the turns
    before a flush (whose context was rebuilt) are covered too."""
    nodes = trace["nodes"]
    calls = [c for c in trace["calls"] if c.get("node") is not None]
    par = lambda c: nodes[c["node"]].get("parent") if 0 <= c["node"] < len(nodes) else None
    # a turn the harness discarded and resampled (verifiers_resample.patch): the next call was asked from the same
    # context, so its node has the same parent; the discarded turn is never a training segment
    discarded = {calls[k]["node"] for k in range(len(calls) - 1) if par(calls[k]) is not None and par(calls[k]) == par(calls[k + 1])}
    ends = [c["node"] for c in calls if c["node"] not in discarded]
    anc = set()
    paths = {}
    for e in ends:
        path, i = [], e
        while i is not None and 0 <= i < len(nodes) and "message" in nodes[i]:
            path.append(i)
            i = nodes[i].get("parent")
        paths[e] = path[::-1]
        anc.update(path[1:])
    return [[nodes[i]["message"] for i in p] for e, p in paths.items() if e not in anc or e == ends[-1]]


def _text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c or ""


QUEUED = ("Queued: this full evaluation runs right after your forecast", "Queued: this full job runs right after your forecast",
          "Your queued full evaluation:", "Your queued full job:")   # live forced forecasting (v5c), no TAG


def classify(m: dict, prev_call: dict | None) -> str | None:
    t = _text(m)
    if m["role"] == "tool" and any(q in t for q in QUEUED):
        return "queued_eval"
    if TAG not in t:
        return None
    if m["role"] == "user" and "without a tool call" in t:
        return "continue"
    if "Not run: your workspace is identical" in t:
        return "duplicate_refused"
    if "Refused: call flush" in t:
        return "flush_gate_refused"
    if "Submission recorded." in t:
        return "submit_intercepted"   # use-all-time mode: the submit did nothing, the session continued
    if prev_call and prev_call.get("name") == "submit":
        return "submit_refused"
    if "Plateau:" in t:
        return "plateau_flush_request"
    if m["role"] == "tool":
        return "status_lines"
    return "other"


def interventions(chain: list[dict]) -> list[dict]:
    out = []
    for i, m in enumerate(chain):
        if m["role"] not in ("tool", "user") or i == 0:
            continue
        prev = next((chain[j] for j in range(i - 1, -1, -1) if chain[j]["role"] == "assistant"), None)
        call = None
        if prev and m["role"] == "tool":
            call = next((c for c in prev.get("tool_calls") or [] if c.get("id") == m.get("tool_call_id")), None)
        kind = classify(m, call)
        if kind:
            out.append({"index": i, "kind": kind})
    return out


# ----------------------------------------------------------------------------- the rewrite

def _clean_observation(text: str) -> str:
    return "\n".join(l for l in text.splitlines() if TAG not in l).strip()


def plan(chain: list[dict], iv: dict) -> dict:
    """The structural change (rule-based) and the agent turns the rewriter may edit."""
    i, kind = iv["index"], iv["kind"]
    msg = chain[i]
    a_before = [j for j in range(i) if chain[j]["role"] == "assistant"]
    a_after = [j for j in range(i + 1, len(chain)) if chain[j]["role"] == "assistant"][:FOLLOW_TURNS]
    drop_call = None
    if kind in ("submit_refused", "submit_intercepted", "duplicate_refused", "flush_gate_refused", "continue"):
        caller = a_before[-1] if a_before else None
        calls = (chain[caller].get("tool_calls") or []) if caller is not None else []
        if kind != "continue" and len(calls) > 1:
            # the turn also did other things: only this call and its answer go; the turn's own text is editable
            removed, drop_call = [i], (caller, msg.get("tool_call_id"))
            a_after = [caller] + a_after
        else:
            removed = [caller, i] if caller is not None else [i]   # the call (or text-only reply) and its answer go
        change = ("The agent's turn that made this call (or ended without a tool call) and the harness's answer are "
                  "deleted; the agent's next turn now directly follows the observation before the deleted turn."
                  if drop_call is None else
                  "This tool call and the harness's answer are deleted from the agent's turn (its other calls stay).")
        if kind in ("submit_refused", "submit_intercepted"):
            change += (" In the training data the agent never tried to submit at this point: it simply keeps working "
                       "because it has time left.")
        observation = None
    else:
        removed = []
        observation = _clean_observation(_text(msg))
        change = ("The harness lines are deleted from this observation; the agent sees only the remaining text."
                  + (" The agent still calls flush next, now on its own initiative." if kind == "plateau_flush_request" else ""))
    # later turns that still refer to the deleted text join the edit window (up to LATER_MAX)
    nxt = next((k for k in range(i + 1, len(chain)) if chain[k]["role"] in ("tool", "user") and TAG in _text(chain[k])),
               len(chain))
    nxt_caller = max([k for k in range(i + 1, nxt) if chain[k]["role"] == "assistant"], default=None) if nxt < len(chain) else None
    a_after = [j for j in a_after if j != nxt_caller]   # the next intervention's own call is that intervention's to edit
    later = [j for j in range(i + 1, min(len(chain), nxt)) if chain[j]["role"] == "assistant"
             and j not in a_after and j != nxt_caller]
    later = [j for j in later[:LATER_TURNS]
             if LATER_REF.search((chain[j].get("reasoning_content") or "") + " " + _text(chain[j]))][:LATER_MAX]
    return {"kind": kind, "index": i, "removed": removed, "observation": observation, "change": change,
            "context": a_before[-CONTEXT_TURNS:], "editable": a_after + later, "drop_call": drop_call}


def _turn_text(m: dict, n: int | None = None, editable: bool = False) -> str:
    lines = [f"--- agent turn{'' if n is None else f' {n}'}{' (EDITABLE)' if editable else ''}"]
    if m.get("reasoning_content"):
        lines.append("[reasoning]\n" + m["reasoning_content"][-FIELD_CHARS:])
    if _text(m).strip():
        lines.append("[content]\n" + _text(m)[-FIELD_CHARS:])
    for c in m.get("tool_calls") or []:
        arg = EDITABLE_ARGS.get(c.get("name"))
        if editable and arg:
            try:
                val = json.loads(c.get("arguments") or "{}").get(arg, "")
            except ValueError:
                val = ""
            lines.append(f"[tool call {c.get('name')}; its `{arg}` argument is EDITABLE as field \"{arg}\"]\n{val}")
        else:
            lines.append(f"[tool call {c.get('name')}] {str(c.get('arguments'))[:1500]}")
    return "\n".join(lines)


def _msg_text(m: dict) -> str:
    if m["role"] == "assistant":
        return _turn_text(m)
    return f"--- {m['role']} message\n" + "\n".join(l for l in _text(m).splitlines() if TAG not in l)[-2500:]


def visible_before(chain: list[dict], p: dict) -> str:
    """What the agent could see before the edited turns (harness lines and removed messages excluded)."""
    i = p["index"]
    return "\n".join(_msg_text(chain[j]) for j in range(1, i) if j not in p["removed"]) + (
        "" if p["observation"] is None else "\n--- tool result\n" + p["observation"])


SYSTEM_V1 = """You prepare agent trajectories for supervised fine-tuning. During data collection a supervising \
harness sometimes inserted messages into an AI research agent's conversation (status lines, refusals, requests \
to restart). In the training data those messages are deleted, so the agent must look as if it decided \
everything on its own. Your job: make the smallest edits to the agent's own reasoning and text so that nothing \
it says depends on, quotes, or alludes to a deleted message. The agent's actions (tool calls) are fixed and \
cannot change; its reasoning must still lead naturally to them. Do not add new information, do not mention \
any harness, reviewer, supervisor, gate or refusal, and keep the agent's voice."""

SYSTEM = SYSTEM_V1 + """

Rules:
- The agent never learns that any rule, schedule, limit, reviewer or refusal exists. Do not restate a rule in the \
agent's voice ("the criteria require...", "I am not allowed to...", "I must restart", "before submitting I need..."): \
the rule itself is the leak. Never use the words criteria, required, allowed, rejected, refused, accepted, harness, \
reviewer, supervisor, gate.
- If the agent keeps working instead of submitting, make that its own choice grounded in what it can see (time left on \
its clock, its scores, ideas it has not tried), e.g. "With over 3 h left, another idea is worth trying first."
- If the agent restarts (flush), its reasons must come from evidence it can see (its own scores and attempts), in its \
own words; do not copy the deleted text.
- Never state a fact the agent did not observe: no score, duration, job number or count that appears only in the \
deleted text. Do not delete facts the agent did see earlier.
- Edit as little as possible: no typo fixes, no rewording of sentences that do not leak.
- If the deleted text was a refused or intercepted submit, the agent never tried to submit then: remove any statement \
that it submitted, that a submission was recorded, accepted, rejected or replaced, or that it must keep working; \
continuing must read as its own choice (it has time left).
- Never claim a result that only the deleted text reported, e.g. "the score is back to 0.29" when that number came from \
a deleted refusal; say what the agent did instead ("I restored the job-24 code").
- If the agent's turn makes no sense without the deleted text and cannot be repaired by small edits, answer "drop"."""

USER_V1 = """What is deleted ({kind}):
{change}

Deleted harness text (the agent will never see it):
<<<
{deleted}
>>>
{observation_block}
Context before (not editable):
{context}

Agent turns that follow (edit only these, only their [reasoning] and [content]):
{editable}

Answer with one JSON object and nothing else:
{{"verdict": "keep" | "edit", "edits": [{{"turn": <turn number>, "field": "reasoning" | "content", \
"find": "<exact text copied from that field>", "replace": "<new text>"}}], "note": "<one sentence>"}}
"keep" means no edit is needed (nothing refers to the deleted text). Each "find" must be copied exactly and \
appear once in its field; use replace "" to delete a span."""

USER = """What is deleted ({kind}):
{change}

Deleted harness text (the agent will never see it):
<<<
{deleted}
>>>

What the agent could see before (its earlier turns and observations, harness lines removed):
<<<
{visible}
>>>
{observation_block}
Agent turns that follow (edit only these: their [reasoning], [content], and any argument marked EDITABLE):
{editable}
{feedback}
Answer with one JSON object and nothing else:
{{"verdict": "keep" | "edit" | "drop", "edits": [{{"turn": <turn number>, "field": "reasoning" | "content" | \
"<argument name>", "find": "<exact text copied from that field>", "replace": "<new text>"}}], "note": "<one sentence>"}}
"keep" means no edit is needed. Each "find" must be copied exactly and appear once in its field; use replace "" to \
delete a span."""

CHECK_SYSTEM = """You audit training data for an AI research agent. The agent must appear to have worked alone, \
with no supervisor, rules imposed from outside, refusals or reviewers."""

CHECK_USER = """Here are some of the agent's turns. Does anything in them quote, depend on, or imply an outside \
supervisor, a rule the agent was told (e.g. about when it may submit or must restart), a refusal, or a message the \
agent never received? Answer with one JSON object: {{"implies_supervisor": true | false, "quote": "<the offending \
text, or empty>"}}

{turns}"""


def build(chain: list[dict], p: dict, feedback: str = "") -> list[dict]:
    i = p["index"]
    deleted = _text(chain[i]) if p["observation"] is None else "\n".join(l for l in _text(chain[i]).splitlines() if TAG in l)
    if p["removed"] and chain[p["removed"][0]]["role"] == "assistant":
        deleted = _turn_text(chain[p["removed"][0]]) + "\n--- harness answer\n" + deleted
    obs = "" if p["observation"] is None else f"\nThe observation the agent now sees instead:\n<<<\n{p['observation'][-3000:]}\n>>>\n"
    ctx = "\n".join(_turn_text(chain[j]) for j in p["context"] if j not in p["removed"]) or "(none)"
    ed = "\n".join(_turn_text(chain[j], n, True) for n, j in enumerate(p["editable"], 1))
    vis = visible_before(chain, p)[-12000:]
    fb = f"\nYour previous answer had these problems; fix them:\n{feedback}\n" if feedback else ""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(kind=p["kind"], change=p["change"], deleted=deleted[-4000:],
                                                    visible=vis, observation_block=obs, editable=ed, feedback=fb)}]


def parse(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except ValueError:
        return None


def apply(chain: list[dict], p: dict, ans: dict) -> tuple[list[dict], list[str]]:
    """The edited copies of the editable turns, and problems (bad find strings, leaks, duplicated text)."""
    turns = [dict(chain[j]) for j in p["editable"]]
    if p.get("drop_call"):   # structural: the deleted call goes from the turn that made it
        turn_i, call_id = p["drop_call"]
        for t, j in zip(turns, p["editable"]):
            if j == turn_i:
                t["tool_calls"] = [c for c in t.get("tool_calls") or [] if c.get("id") != call_id]
    originals = [dict(chain[j]) for j in p["editable"]]
    problems, echo = [], []
    for e in (ans or {}).get("edits") or []:
        try:
            t = turns[int(e["turn"]) - 1]
        except (KeyError, ValueError, IndexError, TypeError):
            problems.append(f"bad turn {e.get('turn')}")
            continue
        field = e.get("field")
        if field in ("reasoning", "content"):
            key = "reasoning_content" if field == "reasoning" else "content"
            src = t.get(key) or ""
            n_found = src.count(e.get("find", "")) if e.get("find") else 0
            if not isinstance(src, str) or n_found != 1:
                problems.append(f"find {'not found' if n_found == 0 else 'not unique'} in turn {e.get('turn')} "
                                f"{field}: {str(e.get('find'))[:60]!r}")
                continue
            t[key] = src.replace(e["find"], e.get("replace", ""))
            continue
        calls = [dict(c) for c in t.get("tool_calls") or []]
        ok = False
        for c in calls:
            if EDITABLE_ARGS.get(c.get("name")) != field:
                continue
            try:
                args = json.loads(c.get("arguments") or "{}")
            except ValueError:
                continue
            val = str(args.get(field, ""))
            if e.get("find") and val.count(e["find"]) == 1:
                args[field] = val.replace(e["find"], e.get("replace", ""))
                c["arguments"] = json.dumps(args)
                ok = True
                echo.append((e["find"], e.get("replace", "")))   # the flush card repeats the summary
        if ok:
            t["tool_calls"] = calls
        else:
            problems.append(f"argument edit failed in turn {e.get('turn')} {field}: {str(e.get('find'))[:60]!r}")
    for n, (t, o) in enumerate(zip(turns, originals), 1):   # an edit must not duplicate text that was already there
        for k in ("reasoning_content", "content"):
            before, after = o.get(k) or "", t.get(k) or ""
            for line in {l.strip() for l in after.splitlines() if len(l.strip()) >= 40}:
                if after.count(line) > max(1, before.count(line)):
                    problems.append(f"duplicated text in turn {n} {k}: {line[:60]!r}")
    for n, t in enumerate(turns, 1):
        texts = [(k, t.get(k) or "") for k in ("reasoning_content", "content")]
        for c in t.get("tool_calls") or []:
            if EDITABLE_ARGS.get(c.get("name")):
                texts.append((f"{c.get('name')} argument", str(c.get("arguments"))))
        for key, txt in texts:
            for hit in set(LEAK.findall(txt)):
                problems.append(f"leak in turn {n} {key}: {hit!r}")
    return turns, problems


def copied_facts(deleted: str, visible: str, after: str) -> list[str]:
    """Numbers (2+ digits, or decimals) and 6-word phrases that appear in the deleted text and in the edited turns,
    but nowhere the agent could see: facts carried over from a message it never received."""
    num = re.compile(r"\d+\.\d+|\d{2,}")
    words = lambda x: re.findall(r"[a-z0-9']+", x.lower())
    grams = lambda w: {" ".join(w[k:k + 6]) for k in range(len(w) - 5)}
    out = sorted((set(num.findall(deleted)) & set(num.findall(after))) - set(num.findall(visible)))
    g = (grams(words(deleted)) & grams(words(after))) - grams(words(visible))
    return [f"number {x}" for x in out] + [f"phrase '{x}'" for x in sorted(g)[:5]]


async def ask(client: httpx.AsyncClient, base_url: str, model: str, msgs: list[dict]) -> str:
    r = await client.post(base_url.rstrip("/") + "/chat/completions", json={
        "model": model, "messages": msgs, "max_tokens": 3000, "temperature": 0.3,
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


async def main(a) -> None:
    random.seed(0)
    items = []
    for f in sorted(glob.glob(a.traces)):
        for line in _read(f).splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for t in rec.get("traces", []):
                task = t["task"]["data"]["problem"]["task"]
                seen = set()
                for ch in chains(t):
                    for iv in interventions(ch):
                        key = json.dumps(ch[iv["index"]], sort_keys=True)[:400]
                        if key in seen:
                            continue
                        seen.add(key)
                        p = plan(ch, iv)
                        if p["editable"]:
                            items.append((task, ch, p))
    by = {}
    for it in items:
        by.setdefault(it[2]["kind"], []).append(it)
    pick = [x for k in sorted(by) for x in random.sample(by[k], min(a.max_per_type, len(by[k])))]
    print({k: len(v) for k, v in by.items()}, "-> sampled", len(pick))
    out = []
    async with httpx.AsyncClient(timeout=600) as client:
        model = a.model or (await client.get(a.base_url.rstrip("/") + "/models")).json()["data"][0]["id"]
        sem = asyncio.Semaphore(8)

        async def one(task, ch, p):
            feedback, attempts = "", 0
            while True:
                attempts += 1
                msgs = build(ch, p, feedback)
                async with sem:
                    raw = await ask(client, a.base_url, model, msgs)
                ans = parse(raw)
                turns, problems = apply(ch, p, ans)
                if ans and ans.get("verdict") == "drop":
                    break
                after_txt = "\n".join(_turn_text(t, n, True) for n, t in enumerate(turns, 1))
                deleted_txt = _text(ch[p["index"]])   # harness text only (the agent's own deleted words may recur)
                problems += [f"copied from deleted text: {x}" for x in
                             copied_facts(deleted_txt, visible_before(ch, p), after_txt)]
                async with sem:
                    chk = parse(await ask(client, a.base_url, model, [
                        {"role": "system", "content": CHECK_SYSTEM},
                        {"role": "user", "content": CHECK_USER.format(turns=after_txt[-12000:])}]))
                if chk and chk.get("implies_supervisor"):
                    problems.append(f"audit: implies a supervisor: {str(chk.get('quote'))[:200]!r}")
                if not problems or attempts >= 2:
                    break
                feedback = "\n".join(f"- {x}" for x in problems)
            before = [_turn_text(ch[j], n) for n, j in enumerate(p["editable"], 1)]
            after = [_turn_text(t, n) for n, t in enumerate(turns, 1)]
            orig_leaks = [h for j in p["editable"] for k in ("reasoning_content", "content")
                          for h in LEAK.findall(ch[j].get(k) or "")]
            ratio = difflib.SequenceMatcher(None, "\n".join(before), "\n".join(after)).ratio()
            status = ("dropped" if (ans or {}).get("verdict") == "drop" else "flagged" if problems else "clean")
            return {"task": task, "kind": p["kind"], "change": p["change"], "status": status, "attempts": attempts,
                    "verdict": (ans or {}).get("verdict"),
                    "note": (ans or {}).get("note"), "edits": (ans or {}).get("edits"), "problems": problems,
                    "original_leak_hits": orig_leaks, "similarity": round(ratio, 4),
                    "deleted": msgs[1]["content"].split("<<<")[1].split(">>>")[0].strip()[-2500:],
                    "before": before, "after": after, "raw": None if ans else raw[:2000]}

        out = await asyncio.gather(*(one(*x) for x in pick))
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "rewrites.json").write_text(json.dumps(out, indent=1))
    md = ["# Harness-message rewrites (proof of concept)\n"]
    for n, r in enumerate(out, 1):
        md.append(f"## {n}. {r['task']} - {r['kind']} - {r['status']} (verdict {r['verdict']}, {r['attempts']} attempt(s)) "
                  f"- similarity {r['similarity']}\n")
        md.append(f"**Structural change:** {r['change']}\n\n**Deleted:**\n```\n{r['deleted']}\n```\n")
        md.append(f"**Rewriter note:** {r['note']}\n\n**Problems:** {r['problems'] or 'none'}; "
                  f"leak hits in the original: {sorted(set(r['original_leak_hits'])) or 'none'}\n")
        for b, af in zip(r["before"], r["after"]):
            if b == af:
                md.append(f"<details><summary>unchanged turn</summary>\n\n```\n{b[-3000:]}\n```\n</details>\n")
            else:
                diff = "\n".join(difflib.unified_diff(b.splitlines(), af.splitlines(), "before", "after", n=1, lineterm=""))
                md.append(f"**Edited turn (diff):**\n```diff\n{diff[:6000]}\n```\n")
    (d / "rewrites.md").write_text("\n".join(md))
    s = {"n": len(out), "clean": sum(r["status"] == "clean" for r in out), "flagged": sum(r["status"] == "flagged" for r in out),
         "dropped": sum(r["status"] == "dropped" for r in out),
         "keep": sum(r["verdict"] == "keep" for r in out), "edit": sum(r["verdict"] == "edit" for r in out),
         "unparsed": sum(r["verdict"] is None for r in out),
         "with_problems": sum(bool(r["problems"]) for r in out),
         "leaks_left": sum(any(p.startswith("leak") for p in r["problems"]) for r in out),
         "had_leaks_before": sum(bool(r["original_leak_hits"]) for r in out)}
    (d / "summary.json").write_text(json.dumps(s, indent=1))
    print(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--base-url", default="http://localhost:8002/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-type", type=int, default=6)
    asyncio.run(main(ap.parse_args()))
