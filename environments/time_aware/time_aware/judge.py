"""Plateau judge for Harness Forcing (user, Nov 20).

After each full official evaluation (from the `force_judge_min_evals`-th since the last restart),
the harness asks the policy model itself, in a separate call outside the agent's trajectory,
whether the agent is still making progress. The judge plays an impatient human researcher
reviewing the agent's recent work, who gets annoyed by narrow tweaks to one idea; casting it as
someone else reviewing an agent counters the model's bias towards its own work.

What the judge sees is a slice of the agent's own context: its last few turns before each recent
evaluation, the code diff each evaluation tested, and the scores. No per-task information the
agent lacks (no noise estimates, no hidden settings), so a student distilled from forced
rollouts can learn when to restart from its own context. The agent and its clock are paused
while the judge runs (the agent is waiting for a tool result; the measured wall time of the
call is excluded from the time used, ClockState.paused_s).

Nothing here enters the training trajectory: the agent sees only the verdict's reason, inside
the harness's flush request.
"""

from __future__ import annotations

import base64
import difflib
import json
import re

import httpx

FULL_EVAL_MARK = "This full job took"   # time_tools._mlsbench_job: the line every full evaluation reports
TURN_CHARS = 1500       # per assistant field (reasoning, text, each tool call), tail kept
TOOL_RESULT_CHARS = 400
EVAL_RESULT_CHARS = 600
DIFF_CHARS = 4000

SYSTEM = """You are a senior human ML researcher supervising an AI research agent. The agent works alone on a \
research task under a fixed time budget and you check in on its progress after each official evaluation. You are \
impatient: time is limited, and you get annoyed when the agent keeps making narrow tweaks to the same idea \
(hyperparameter nudges, small refactors, re-runs of near-identical code) whose scores have stopped moving. You \
are glad to let it continue when it is trying genuinely different ideas or when its recent changes are still \
clearly paying off. You are not the agent and you did not write its code; judge its work as an outside reviewer."""

INSTRUCTIONS = """Below are the agent's last {k} official evaluations: for each, what the agent did and thought \
just before it (its last few turns), the code change the evaluation tested, and the score. Higher scores are \
better. All scores so far, in order: {scores}. Best so far: {best}.

Decide whether the agent has plateaued: its recent evaluations are variations of one idea that have stopped \
improving, so it should step back and try a substantively different approach. Answer with one JSON object and \
nothing else:
{{"verdict": "plateaued" or "progressing", "reason": "<one sentence, addressed to the agent>"}}

{body}"""


INSTRUCTIONS_SINCE_RESTART = """Below are the agent's last {k} official evaluations since it last restarted with a fresh \
approach: for each, what the agent did and thought just before it (its last few turns), the code change the evaluation \
tested, and the score. Higher scores are better. Scores since that restart, in order: {scores}. Best since that \
restart: {best}.

Decide whether the agent has plateaued: its recent evaluations are variations of one idea that have stopped \
improving, so it should step back and try a substantively different approach. Answer with one JSON object and \
nothing else:
{{"verdict": "plateaued" or "progressing", "reason": "<one sentence, addressed to the agent>"}}

{body}"""

_BLOB = re.compile(r"\S{160,}")   # base64 payloads, label/number dumps: noise for the judge


def clean(text: str) -> str:
    """Drop long unbroken tokens (e.g. base64-encoded predictions) from an evaluation result."""
    return _BLOB.sub(lambda m: f"<{len(m.group(0))} characters omitted>", text or "")


def _tail(s: str | None, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else "..." + s[-n:]


def _decode(program: str) -> dict[str, str]:
    try:
        sol = json.loads(program)
    except (TypeError, ValueError):
        return {}
    out = {}
    for rel, b64 in sol.get("files", {}).items():
        try:
            out[rel] = base64.b64decode(b64).decode("utf-8", errors="replace")
        except Exception:
            out[rel] = "<binary>"
    for rel in sol.get("deleted", []):
        out[rel] = "<deleted>"
    return out


def code_diff(prev_program: str | None, program: str, limit: int = DIFF_CHARS) -> tuple[str, int]:
    """Unified diff of the edited files between two workspace snapshots (mlsbench.snapshot_solution),
    and the number of changed lines. With no earlier snapshot, the diff against the pristine scaffold."""
    a, b = _decode(prev_program) if prev_program else {}, _decode(program)
    chunks, n = [], 0
    for rel in sorted(set(a) | set(b)):
        if a.get(rel) == b.get(rel):
            continue
        d = list(difflib.unified_diff((a.get(rel) or "").splitlines(), (b.get(rel) or "").splitlines(),
                                      f"a/{rel}", f"b/{rel}", n=2, lineterm=""))
        n += sum(1 for l in d if l[:1] in "+-" and not l.startswith(("+++", "---")))
        chunks.append("\n".join(d))
    text = "\n".join(chunks) or "(no change to the edited files)"
    if len(text) > limit:
        text = text[:limit] + f"\n... (diff truncated; {n} changed lines in all)"
    return text, n


def _render_turn(m) -> str:
    parts = []
    if getattr(m, "reasoning_content", None):
        parts.append("[thinking] " + _tail(m.reasoning_content, TURN_CHARS))
    if getattr(m, "content", None) and isinstance(m.content, str) and m.content.strip():
        parts.append("[says] " + _tail(m.content, TURN_CHARS))
    for tc in getattr(m, "tool_calls", None) or []:
        parts.append(f"[calls {tc.name}] " + _tail(tc.arguments, TURN_CHARS))
    return "\n".join(parts)


def eval_windows(messages: list, k: int, turns: int) -> list[dict]:
    """The agent's last `turns` assistant turns (with short tool results) before each of the last `k`
    full evaluations in `messages`, oldest first. Each: {"turns": text, "result": eval result text}."""
    marks = [i for i, m in enumerate(messages)
             if getattr(m, "role", None) == "tool" and isinstance(m.content, str) and FULL_EVAL_MARK in m.content]
    out = []
    for j, i in enumerate(marks[-k:]):
        start = marks[marks.index(i) - 1] + 1 if marks.index(i) > 0 else 0
        span = messages[start:i]
        a_idx = [x for x, m in enumerate(span) if getattr(m, "role", None) == "assistant"][-(turns + 1):]  # + the eval call
        lo = a_idx[0] if a_idx else len(span)
        lines = []
        for m in span[lo:]:
            role = getattr(m, "role", None)
            if role == "assistant":
                lines.append(_render_turn(m))
            elif role == "tool" and isinstance(m.content, str):
                lines.append("[tool result] " + _tail(m.content, TOOL_RESULT_CHARS))
        out.append({"turns": "\n".join(l for l in lines if l), "result": _tail(messages[i].content, EVAL_RESULT_CHARS)})
    return out


def build_prompt(windows: list[dict], notes: list[dict], scores: list, best: float,
                 since_restart: bool = False) -> list[dict]:
    """Chat messages for the judge. `notes`: one per full evaluation (job, score, valid, diff), aligned
    with the last len(windows) entries. since_restart (force_judge_since_restart, Nov 22): `scores` and `best` are
    those since the last restart (the judge sees nothing from before it; the instructions are otherwise the same), and
    long unbroken tokens are dropped from the results."""
    body = []
    notes = notes[-len(windows):] if windows else []
    for n, (w, note) in enumerate(zip(windows, notes), 1):
        sc = "rejected by the edit rules (score 0)" if not note.get("valid") else (
            f"{note['score']:.4f}" if note.get("score") is not None else "no score")
        body.append(f"=== Evaluation {n} of {len(windows)} (job {note.get('job')}): score {sc}\n"
                    f"--- What the agent did before it\n{w['turns'] or '(nothing recorded)'}\n"
                    f"--- Code change tested ({note.get('diff_lines', 0)} changed lines vs. the previous evaluation)\n"
                    f"{note.get('diff', '')}\n--- Result\n{clean(w['result']) if since_restart else w['result']}")
    fmt = ", ".join("rejected" if s is None else f"{s:.4f}" for s in scores) or "none"
    if since_restart:
        user = INSTRUCTIONS_SINCE_RESTART.format(k=len(windows), scores=fmt,
                                                 best=f"{best:.4f}" if best >= 0 else "none", body="\n\n".join(body))
    else:
        user = INSTRUCTIONS.format(k=len(windows), scores=fmt, best=f"{best:.4f}" if best >= 0 else "none",
                                   body="\n\n".join(body))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


IDLE_INSTRUCTIONS = """The agent has not run an official evaluation for {minutes:.0f} minutes. Below is what it did \
since its last evaluation (its last {n} turns). Scores of its evaluations so far, in order: {scores}. Best so far: {best}.

Decide whether it has been waiting or idling (sleeping, polling, re-reading, making no real progress) rather \
than working towards a better solution. Running a long experiment and checking on it is work. Answer with one JSON \
object and nothing else:
{{"verdict": "plateaued" or "progressing", "reason": "<one sentence, addressed to the agent>"}}
("plateaued" here means it should step back and try something substantively different.)

{body}"""


def idle_window(messages: list, turns: int) -> str:
    """The agent's last `turns` assistant turns (with short tool results) since its latest full evaluation."""
    marks = [i for i, m in enumerate(messages)
             if getattr(m, "role", None) == "tool" and isinstance(m.content, str) and FULL_EVAL_MARK in m.content]
    span = messages[(marks[-1] + 1) if marks else 0:]
    a_idx = [x for x, m in enumerate(span) if getattr(m, "role", None) == "assistant"][-turns:]
    lines = []
    for m in span[a_idx[0]:] if a_idx else []:
        role = getattr(m, "role", None)
        if role == "assistant":
            lines.append(_render_turn(m))
        elif role == "tool" and isinstance(m.content, str):
            lines.append("[tool result] " + _tail(m.content, TOOL_RESULT_CHARS))
    return "\n".join(l for l in lines if l)


def build_idle_prompt(window: str, scores: list, best: float, minutes: float, turns: int) -> list[dict]:
    fmt = ", ".join("rejected" if s is None else f"{s:.4f}" for s in scores) or "none"
    user = IDLE_INSTRUCTIONS.format(minutes=minutes, n=turns, scores=fmt, best=f"{best:.4f}" if best >= 0 else "none",
                                    body=window or "(no turns recorded)")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> tuple[str | None, str]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "")).strip().lower()
            if v in ("plateaued", "progressing"):
                return v, str(d.get("reason", "")).strip()
        except ValueError:
            pass
    low = text.lower()
    if "plateaued" in low and "progressing" not in low:
        return "plateaued", ""
    if "progressing" in low and "plateaued" not in low:
        return "progressing", ""
    return None, ""


async def resolve_model(base_url: str, model: str, client: httpx.AsyncClient) -> str:
    """`model`, or (empty) the first base model the server lists: the policy model itself."""
    if model:
        return model
    r = await client.get(base_url.rstrip("/") + "/models")
    data = r.json().get("data", [])
    base = [d["id"] for d in data if not d.get("parent")] or [d["id"] for d in data]
    return base[0]


async def ask(base_url: str, model: str, messages: list[dict], samples: int, max_tokens: int,
              timeout_s: float) -> dict:
    """Ask the judge `samples` times (thinking off); a majority of usable answers decides.
    Returns {"plateaued": bool | None, "reason", "verdicts", "model"}; None when no answer was usable."""
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        model = await resolve_model(base_url, model, client)
        r = await client.post(base_url.rstrip("/") + "/chat/completions", json={
            "model": model, "messages": messages, "n": samples, "max_tokens": max_tokens,
            "temperature": 0.7, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        texts = [c.get("message", {}).get("content") or "" for c in r.json().get("choices", [])]
    parsed = [parse_verdict(t) for t in texts]
    votes = [v for v, _ in parsed if v]
    if not votes:
        return {"plateaued": None, "reason": "", "verdicts": parsed, "model": model}
    plateau = votes.count("plateaued") > len(votes) / 2
    want = "plateaued" if plateau else "progressing"
    reason = next((r for v, r in parsed if v == want and r), "")
    return {"plateaued": plateau, "reason": reason, "verdicts": parsed, "model": model}
