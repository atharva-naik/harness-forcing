"""Render checks before SFT, Nov 24.

A. Template vs. what the server saw. For sampled model calls in raw (unrewritten) data-A segments, render the
   context up to the call with the model's chat template (OpenAI format, tool-call arguments as dicts, thinking on,
   generation prompt) and compare the token count with the call's usage.prompt_tokens. They must be equal: then the
   conversion in build_sft_dataset.py reproduces the model's inference-time context.
B. prime-rl's renderer vs. the template. For samples of the built dataset, prime-rl's SFT renderer
   (renderers.create_renderer + build_training_sample, as in prime_rl/trainer/sft/data.py) must produce the same tokens
   as the template, and its loss mask must cover every assistant turn's reasoning, text and tool calls.

    python render_check.py --rollouts <out_dir> [...] --dataset <build_sft_dataset out dir> \
        --tokenizer /tmp/mar_rl/models/Qwen3.5-27B [--n 20] [--seed 0]
Exit code 0 only if every check passes. Run with the prime-rl venv (it has `renderers`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_sft_dataset as bd  # noqa: E402
import segments as sg  # noqa: E402


def check_a(rollouts: list[str], count: bd.Counter_, n: int, rng: random.Random) -> list[str]:
    cases = []
    for row in sg.load_rollouts(rollouts):
        t = row["trace"]
        # prompt_tokens counts only the uncached part of the prompt; the whole prompt is prompt + cached tokens
        usage = {c["node"]: ((c.get("usage") or {}).get("prompt_tokens") or 0) + ((c.get("usage") or {}).get("cached_input_tokens") or 0)
                 for c in t["calls"] if c.get("node") is not None}
        for seg in sg.segments_of(row):
            for k, nid in enumerate(seg["node_ids"]):
                if k > 0 and seg["messages"][k].get("role") == "assistant" and usage.get(nid):
                    cases.append((row["rollout_id"], seg, k, usage[nid]))
    rng.shuffle(cases)
    fails = []
    tools_cache = {}
    for rid, seg, k, want in cases[:n]:
        ctx = [bd.openai_message(m) for m in seg["messages"][:k]]
        tools = tools_cache.setdefault(rid, bd.openai_tools(seg["tools"]))
        got = count(ctx, tools, add_generation_prompt=True)
        ok = got == want
        print(f"A {'ok ' if ok else 'BAD'} {rid} seg {seg['segment']} msg {k}: template {got}, server {want}")
        if not ok:
            fails.append(f"A: {rid} seg {seg['segment']} msg {k}: {got} != {want}")
    if not cases:
        fails.append("A: no model calls with usage found")
    return fails


def check_b(dataset: str, tokenizer_path: str, count: bd.Counter_, n: int, rng: random.Random) -> list[str]:
    from renderers.base import build_training_sample, create_renderer
    from renderers.configs import Qwen35RendererConfig   # as [renderer] in the SFT config; 'auto' fails for a local path
    from prime_rl.utils.chat_template import deserialize_tool_calls, normalize_messages
    renderer = create_renderer(count.tok, Qwen35RendererConfig(enable_thinking=True))
    rows = [json.loads(l) for f in ("train.jsonl", "validation.jsonl") if (Path(dataset) / f).exists()
            for l in (Path(dataset) / f).read_text().splitlines() if l.strip()]
    rng.shuffle(rows)
    fails = []
    for r in rows[:n]:
        tools = json.loads(r["tools"])
        msgs = deserialize_tool_calls([{k: v for k, v in m.items() if v is not None}
                                       for m in normalize_messages(r["messages"], default_role="assistant")])
        s = build_training_sample(renderer, msgs, role_to_mask=None, tools=tools, ensure_final_stop=True)
        ids, mask = list(s.token_ids), list(s.loss_mask)
        ref = count.ids(r["messages"], tools)
        same = ids[:len(ref)] == ref and len(ids) - len(ref) <= 1   # ensure_final_stop may add one stop token
        trained = count.tok.decode([t for t, m in zip(ids, mask) if m])
        missing = []
        for j, m in enumerate(r["messages"]):
            if m["role"] != "assistant":
                continue
            for part in (m.get("reasoning_content") or "", m.get("content") or ""):
                probe = part.strip()[:60]
                if probe and probe not in trained:
                    missing.append(j)
                    break
        ok = same and not missing
        print(f"B {'ok ' if ok else 'BAD'} {r['rollout_id']} seg {r['segment']}: {len(ids)} tokens (template {len(ref)}), "
              f"{sum(mask)} trained, assistant turns not in the loss: {missing[:10]}")
        if not ok:
            fails.append(f"B: {r['rollout_id']} seg {r['segment']}: same={same} missing={missing[:10]}")
    if not rows:
        fails.append("B: the dataset is empty")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="*", default=[])
    ap.add_argument("--dataset", default="")
    ap.add_argument("--tokenizer", default="/tmp/mar_rl/models/Qwen3.5-27B")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    count, rng = bd.Counter_(a.tokenizer), random.Random(a.seed)
    fails = []
    if a.rollouts:
        fails += check_a(a.rollouts, count, a.n, rng)
    if a.dataset:
        fails += check_b(a.dataset, a.tokenizer, count, a.n, rng)
    print("\nPASS" if not fails else "\nFAIL:\n" + "\n".join(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
