"""Build the SFT dataset for blog experiment 3 from rewritten segments, Nov 24.

Input: one or more segments.jsonl written by chunked_rewrite.py. Only segments with status clean or clean_passthrough
are used; flagged and error segments are counted and left out.

Per segment:
1. Cut before any user message after the first one (a continuation or compaction prompt that survived). The Qwen3.5
   template keeps reasoning only for assistant turns after the last user message, so a later user message would
   change what the earlier turns look like.
2. Drop trailing non-assistant messages (they carry no loss).
3. Convert to the OpenAI chat format prime-rl's SFT loader takes: assistant messages with reasoning_content, content
   and tool_calls [{"id", "type": "function", "function": {"name", "arguments": <JSON string>}}]; tool messages with
   tool_call_id; tools as [{"type": "function", "function": {"name", "description", "parameters"}}], stored as a JSON
   string in the `tools` column.
4. Count tokens with the model's chat template. A segment longer than --max-tokens is cut at an assistant-turn
   boundary, keeping the longest prefix that fits (a prefix is exactly what the model saw up to that turn). Turns are
   never removed from the middle.
5. Split by rollout (not by segment): --val-frac of rollouts go to validation.
6. The student's prompt (Nov 26): the forced rollouts' task prompt states the Harness Forcing rules ("The harness
   enforces this schedule ..."). The student is evaluated with the tools offered and no forcing
   (configs/eval_mlsbench_tools.toml), so in every user message the rules block is replaced by the tools-offered
   prompt's text (forcing.student_prompt_swap of --forced-config; exact, tests/test_tools_offered.py). The tools are the
   same in both harnesses. A sample whose task prompt (first user message) lacks the rules block is left out (counted in stats.json).
   --keep-forced-prompt turns this off.

Output (a directory load_dataset() reads as a dataset with train and validation splits):
  <out>/train.jsonl, <out>/validation.jsonl, <out>/stats.json, <out>/README.md

    python build_sft_dataset.py --segments <rewrite_dir>/segments.jsonl [...] --out <dir> \
        --tokenizer /tmp/mar_rl/models/Qwen3.5-27B [--max-tokens 262144] [--val-frac 0.1] [--seed 0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segments as sg  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def prompt_swap(config: str) -> tuple[str, str]:
    """(old, new) text of forcing.student_prompt_swap for a Harness Forcing eval config (path or configs/ name)."""
    import re
    import tomllib
    sys.path.insert(0, str(REPO / "environments" / "time_aware"))
    from time_aware import forcing
    from time_aware.servers.time_tools import TimeToolsConfig
    path = Path(config) if Path(config).exists() else REPO / "environments" / "time_aware" / "configs" / config
    text = re.sub(r"\$\{\w+\}", "1", path.read_text())   # launcher placeholders
    tools = tomllib.loads(text)["source"][0]["env"]["taskset"]["tools"]
    tools.pop("judge_base_url", None)
    return forcing.student_prompt_swap(TimeToolsConfig(**tools))


def cut_at_bad_tool_call(msgs: list[dict]) -> tuple[list[dict], bool]:
    """Cut before the first assistant turn whose tool-call arguments are not valid JSON (the model emitted a malformed
    call, which the harness answered with an error; it must not be trained on), then drop trailing non-assistant
    messages. Returns (messages, whether a cut was made)."""
    for k, m in enumerate(msgs):
        for c in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
            try:
                json.loads(c["function"]["arguments"])
            except (ValueError, TypeError, KeyError):
                msgs = msgs[:k]
                while msgs and msgs[-1]["role"] != "assistant":
                    msgs = msgs[:-1]
                return msgs, True
    return msgs, False


def swap_prompt(msgs: list[dict], old: str, new: str) -> bool:
    """Replace the rules block in every user message (the task prompt, and its copy after a restart). False if the
    first user message (the task prompt; the harness's system prompt comes before it) does not carry it."""
    first = next((m for m in msgs if m.get("role") == "user"), None)
    if first is None or not isinstance(first.get("content"), str) or old not in first["content"]:
        return False
    for m in msgs:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            m["content"] = m["content"].replace(old, new)
    return True

USE = ("clean", "clean_passthrough")


def openai_tools(tools: list[dict]) -> list[dict]:
    out = []
    for t in tools:
        f = t.get("function") or t
        out.append({"type": "function", "function": {"name": f.get("name"), "description": f.get("description", ""),
                                                      "parameters": f.get("parameters") or {"type": "object", "properties": {}}}})
    return out


def openai_message(m: dict) -> dict:
    role = m["role"]
    content = m.get("content")
    if isinstance(content, list):
        content = " ".join(x.get("text", "") for x in content if isinstance(x, dict))
    out = {"role": role, "content": content or ""}
    if role == "assistant":
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        calls = []
        for c in m.get("tool_calls") or []:
            raw = (c.get("function") or c).get("arguments")
            args = raw if isinstance(raw, str) else json.dumps(sg.call_args(c), ensure_ascii=False)
            calls.append({"id": c.get("id"), "type": "function", "function": {"name": sg.call_name(c), "arguments": args}})
        if calls:
            out["tool_calls"] = calls
    if role == "tool":
        out["tool_call_id"] = m.get("tool_call_id")
    return out


def prepare(msgs: list[dict]) -> tuple[list[dict], dict]:
    """Steps 1-3. Returns the messages and what was cut."""
    info = {"cut_at_user": None}
    later = sg.later_user_messages(msgs)
    if later:
        info["cut_at_user"] = later[0]
        msgs = msgs[:later[0]]
    while msgs and msgs[-1]["role"] != "assistant":
        msgs = msgs[:-1]
    return [openai_message(m) for m in msgs], info


class Counter_:
    def __init__(self, tokenizer_path: str):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path)

    def __call__(self, msgs: list[dict], tools: list[dict], add_generation_prompt: bool = False) -> int:
        return len(self.ids(msgs, tools, add_generation_prompt))

    def ids(self, msgs: list[dict], tools: list[dict], add_generation_prompt: bool = False) -> list[int]:
        ids = self.tok.apply_chat_template(deserialize(msgs), tools=tools, tokenize=True,
                                           add_generation_prompt=add_generation_prompt, enable_thinking=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)   # a BatchEncoding in newer transformers


def deserialize(msgs: list[dict]) -> list[dict]:
    """Tool-call arguments as dicts, as vLLM and prime-rl pass them to the template (which iterates them with |items)."""
    out = []
    for m in msgs:
        if m.get("tool_calls"):
            m = dict(m, tool_calls=[{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])
                                                       if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
                                    for c in m["tool_calls"]])
        out.append(m)
    return out


def fit(msgs: list[dict], tools: list[dict], count, max_tokens: int) -> tuple[list[dict], int, bool]:
    """Step 4: the longest prefix ending in an assistant turn that fits. Returns (messages, tokens, was_cut)."""
    n = count(msgs, tools)
    if n <= max_tokens:
        return msgs, n, False
    ends = [k for k, m in enumerate(msgs) if m["role"] == "assistant"]
    lo, hi, best = 0, len(ends) - 1, None
    while lo <= hi:   # token counts grow with the prefix, so binary search over assistant-turn ends
        mid = (lo + hi) // 2
        t = count(msgs[:ends[mid] + 1], tools)
        if t <= max_tokens:
            best, lo = (ends[mid], t), mid + 1
        else:
            hi = mid - 1
    if best is None:
        return [], 0, True
    return msgs[:best[0] + 1], best[1], True


def is_val(rollout_id: str, frac: float, seed: int) -> bool:
    h = int(hashlib.sha256(f"{seed}:{rollout_id}".encode()).hexdigest()[:8], 16)
    return (h % 10_000) < frac * 10_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="/tmp/mar_rl/models/Qwen3.5-27B")
    ap.add_argument("--max-tokens", type=int, default=262144)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--statuses", default=",".join(USE), help="rewrite statuses to use (smoke tests only: add flagged)")
    ap.add_argument("--forced-config", default="eval_mlsbench_forcing_v5d.toml",
                    help="the Harness Forcing config the rollouts ran with (for the student-prompt swap)")
    ap.add_argument("--keep-forced-prompt", action="store_true", help="keep the forced prompt (no swap)")
    a = ap.parse_args()
    old, new = (None, None) if a.keep_forced_prompt else prompt_swap(a.forced_config)
    use = tuple(a.statuses.split(","))
    count = Counter_(a.tokenizer)
    status, rows, lens, cut = Counter(), {"train": [], "validation": []}, [], Counter()
    for f in a.segments:
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            status[r.get("status")] += 1
            if r.get("status") not in use:
                continue
            msgs, info = prepare(r["final_messages"])
            if old is not None and not swap_prompt(msgs, old, new):
                cut["prompt_without_rules_block"] += 1
                continue
            tools = openai_tools(r.get("tools") or [])
            if info["cut_at_user"] is not None:
                cut["later_user_message"] += 1
            msgs, bad_call = cut_at_bad_tool_call(msgs)
            cut["cut_before_malformed_tool_call"] += bad_call
            if not any(m["role"] == "assistant" for m in msgs):
                cut["no_assistant_turn"] += 1
                continue
            msgs, n, was_cut = fit(msgs, tools, count, a.max_tokens)
            if not msgs:
                cut["first_turn_too_long"] += 1
                continue
            cut["prefix_cut_for_length"] += was_cut
            lens.append(n)
            split = "validation" if is_val(r["rollout_id"], a.val_frac, a.seed) else "train"
            rows[split].append({"messages": msgs, "tools": json.dumps(tools, ensure_ascii=False),
                                "rollout_id": r["rollout_id"], "task": r["task"], "segment": r["segment"],
                                "n_tokens": n, "rewrite_status": r["status"]})
    if rows["train"] and not rows["validation"]:
        # prime-rl cannot load an empty split (Nov 25 smoke): move the smallest rollout to validation, or, with a
        # single rollout, validate on the training rows (said in stats.json)
        by = {}
        for x in rows["train"]:
            by.setdefault(x["rollout_id"], []).append(x)
        if len(by) > 1:
            rid = min(by, key=lambda r: len(by[r]))
            rows["validation"] = by[rid]
            rows["train"] = [x for x in rows["train"] if x["rollout_id"] != rid]
            cut["validation_from_one_train_rollout"] += 1
        else:
            rows["validation"] = list(rows["train"])
            cut["validation_equals_train"] += 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        with (out / f"{split}.jsonl").open("w") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    q = lambda p: sorted(lens)[min(len(lens) - 1, int(p * len(lens)))] if lens else None
    stats = {"rewrite_status": dict(status), "train": len(rows["train"]), "validation": len(rows["validation"]),
             "tasks": dict(Counter(x["task"] for rs in rows.values() for x in rs)),
             "rollouts": len({x["rollout_id"] for rs in rows.values() for x in rs}),
             "tokens": {"total": sum(lens), "median": statistics.median(lens) if lens else None, "p90": q(0.9),
                        "max": max(lens) if lens else None},
             "cuts": dict(cut), "max_tokens": a.max_tokens, "val_frac": a.val_frac, "seed": a.seed,
             "student_prompt": None if old is None else {"forced_config": a.forced_config, "swapped": True},
             "sources": a.segments}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    (out / "README.md").write_text(
        "# Harness Forcing data A (blog experiment 3)\n\nForced Qwen3.5-27B rollouts (Harness Forcing v5d) on MLS-Bench tasks "
        "outside MLS-Bench-Lite, rewritten so no trace of the harness remains (scripts/time_aware/distill/chunked_rewrite.py), "
        "one sample per context segment. Built by scripts/time_aware/distill/build_sft_dataset.py.\n\n```json\n"
        + json.dumps(stats, indent=1) + "\n```\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
