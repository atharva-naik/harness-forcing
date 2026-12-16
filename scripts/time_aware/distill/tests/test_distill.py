"""Offline tests of the blog-experiment-3 pipeline (segments, chunked rewriter, rollout checks, dataset, behaviour).

    cd scripts/time_aware/distill && /tmp/mar_rl/prime-rl/.venv/bin/python -m pytest -q tests/test_distill.py
No model server or GPU: the rewriter's model is a scripted httpx.MockTransport.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import behaviour  # noqa: E402
import build_sft_dataset as bd  # noqa: E402
import check_rollouts as cr  # noqa: E402
import chunked_rewrite as cw  # noqa: E402
import segments as sg  # noqa: E402

TASK = "Improve the method. Score with run_job."
LEAKY = "The harness says the session continues, so I will try UMAP instead."
FIXED = "Plenty of time is left, so I will try UMAP instead."


def call(name, cid, **args):
    return {"id": cid, "name": name, "arguments": json.dumps(args)}


def a(reasoning, *calls, content=""):
    return {"role": "assistant", "reasoning_content": reasoning, "content": content, "tool_calls": list(calls)}


def tool(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


def make_trace():
    """One rollout: a discarded run_job replaced by a forced forecast, a full evaluation, a forced reflection, an
    intercepted submit, reasoning that names the harness, a forced flush, and a second context segment."""
    msgs = [
        ({"role": "system", "content": "You are a coding agent."}, None, False),                            # 0
        ({"role": "user", "content": TASK}, 0, False),                                                     # 1
        (a("Run it.", call("run_job", "d1", command="evaluate", mode="full")), 1, True),                    # 2 discarded
        (a("A full evaluation is next; predict it first.", call("forecast", "f1", job="eval", low_minutes=2,
                                                                 high_minutes=5, expected_score=0.3)), 1, True),  # 3
        (tool("f1", "Forecast recorded."), 3, False),                                                       # 4
        (a("Now evaluate.", call("run_job", "r1", command="evaluate", mode="full")), 4, True),              # 5
        (tool("r1", "official score over the visible settings: 0.3000\n[clock] used 10m of 5h 00m"), 5, False),  # 6
        (a("Note the result.", call("reflect", "n1", note="0.30, local structure lost")), 6, True),          # 7
        (tool("n1", "Noted."), 7, False),                                                                   # 8
        (a("Good enough.", call("submit", "s1", path=".")), 8, True),                                       # 9
        (tool("s1", "[harness] Submission recorded. You still have 4h 40m, and the session continues until your time is up."), 9, False),  # 10
        (a(LEAKY, call("bash", "b1", command="python try_umap.py")), 10, True),                            # 11
        (tool("b1", "done"), 11, False),                                                                    # 12
        (a("Scores have been flat; restart with a different idea.", call("flush", "x1", summary="Tried PCA+tSNE: 0.30.")), 12, True),  # 13
        ({"role": "system", "content": "You are a coding agent."}, None, False),                            # 14
        ({"role": "user", "content": TASK + "\n\nSummary of earlier work: Tried PCA+tSNE: 0.30."}, 14, False),  # 15
        (a("Try a graph method.", call("bash", "b2", command="python graph.py")), 15, True),               # 16
        (tool("b2", "ok"), 16, False),                                                                      # 17
    ]
    nodes = [{"message": m, "parent": p} for m, p, _ in msgs]
    calls = [{"node": i, "usage": {"prompt_tokens": 100 + i}} for i, (_, _, c) in enumerate(msgs) if c]
    metrics = {"heldout_score": 0.31, "official_score": 0.31, "time_used_frac": 1.0, "n_full_evals": 2.0,
               "n_forecasts": 1.0, "n_forced_reflections": 1.0, "submission_violated": 0.0}
    return {"id": "t1", "nodes": nodes, "calls": calls, "metrics": metrics, "stop_condition": "time_up",
            "tools": [{"type": "function", "name": "bash", "description": "Run bash.", "parameters": {"type": "object",
                       "properties": {"command": {"type": "string"}}}}],
            "task": {"data": {"prompt": TASK, "problem": {"task": "ml-calibration"}}}, "info": {}}


ROW = {"trace": make_trace(), "file": "x", "out_dir": "/runs/dataA_v5d_r1", "task": "ml-calibration",
       "label": "forcing-qwen35-27b-think", "rollout_id": "dataA_v5d_r1/ml-calibration/forcing-qwen35-27b-think/t1"}


def test_segments_and_forced_turns():
    segs = sg.segments_of(ROW)
    assert len(segs) == 2
    s0 = segs[0]
    assert [m["role"] for m in s0["messages"]][:3] == ["system", "user", "assistant"]
    assert 2 not in s0["node_ids"]                       # the discarded run_job is not in the segment
    kinds = {(f["index"], f["kind"]) for f in s0["forced"]}
    idx = {nid: k for k, nid in enumerate(s0["node_ids"])}
    assert (idx[3], "forecast_first") in kinds
    assert (idx[7], "reflect_after_eval") in kinds
    assert (idx[13], "restart") in kinds
    assert [v["kind"] for v in s0["interventions"]] == ["submit_intercepted"]
    assert segs[1]["forced"] == [] and segs[1]["interventions"] == []
    assert sg.later_user_messages(s0["messages"]) == []


def test_chunks_cover_every_message_once():
    s0 = sg.segments_of(ROW)[0]
    for limit in (50, 300, 10 ** 6):
        rngs = cw.chunks(s0["messages"], limit)
        seen = [k for a_, b in rngs for k in range(a_, b + 1)]
        assert seen == list(range(len(s0["messages"])))


def mock_model():
    state = {"first": True}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "tools" not in body:   # the supervisor audit
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(
                {"implies_supervisor": False, "message": None, "quote": ""})}}]})
        user = body["messages"][1]["content"]
        calls = [{"id": "z", "type": "function", "function": {"name": "done_chunk", "arguments": "{}"}}]
        if state["first"] and "Pass 1 of 2, chunk 1 of" in user:
            state["first"] = False
            msgs = sg.segments_of(ROW)[0]["messages"]
            sub = next(k for k, m in enumerate(msgs) if any(sg.call_name(c) == "submit" for c in m.get("tool_calls") or []))
            leak = next(k for k, m in enumerate(msgs) if m.get("reasoning_content") == LEAKY)
            calls = [{"id": "c1", "type": "function", "function": {"name": "delete_message", "arguments": json.dumps({"i": sub, "reason": "intercepted submit"})}},
                     {"id": "c2", "type": "function", "function": {"name": "edit", "arguments": json.dumps(
                         {"i": leak, "field": "reasoning", "find": LEAKY, "replace": FIXED})}}] + calls
        return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": calls}}]})
    return httpx.MockTransport(handler)


def run_rewrite(seg):
    async def go():
        async with httpx.AsyncClient(transport=mock_model(), base_url="http://m") as c:
            return await cw.rewrite_segment(seg, c, "http://m/v1", "m")
    return asyncio.run(go())


def test_chunked_rewrite_removes_harness_and_passes_gates():
    s0 = sg.segments_of(ROW)[0]
    r = run_rewrite(s0)
    assert r["status"] == "clean", r["problems"]
    texts = json.dumps(r["final_messages"])
    assert "Submission recorded" not in texts and "harness" not in texts.lower()
    assert any(m.get("reasoning_content") == FIXED for m in r["final_messages"])
    assert not any(sg.call_name(c) == "submit" for m in r["final_messages"] for c in m.get("tool_calls") or [])
    assert any(sg.call_name(c) == "flush" for m in r["final_messages"] for c in m.get("tool_calls") or [])


def test_unchanged_leak_is_flagged():
    s0 = sg.segments_of(ROW)[0]

    def lazy(request):
        body = json.loads(request.content)
        if "tools" not in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"implies_supervisor": false}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "z", "type": "function", "function": {"name": "done_chunk", "arguments": "{}"}}]}}]})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lazy)) as c:
            return await cw.rewrite_segment(s0, c, "http://m/v1", "m")
    r = asyncio.run(go())
    assert r["status"] == "flagged" and any("harness text left" in p for p in r["problems"])


def test_segment_without_harness_text_still_goes_through_the_model():
    """Dec 2 (user): every segment is read by the rewriter; the tag-based skip is gone."""
    s1 = sg.segments_of(ROW)[1]
    calls = []

    def handler(request):
        calls.append(1)
        return mock_model().handle_request(request)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await cw.rewrite_segment(s1, c, "http://m/v1", "m")
    r = asyncio.run(go())
    assert calls and r["status"] == "clean"


def test_dataset_conversion_cut_and_fit():
    s0 = sg.segments_of(ROW)[0]
    r = run_rewrite(s0)
    msgs = r["final_messages"] + [{"role": "user", "content": "[harness] continue"}, a("x", call("bash", "q", command="ls"))]
    out, info = bd.prepare(msgs)
    assert info["cut_at_user"] == len(r["final_messages"])
    assert out[-1]["role"] == "assistant" and all(m["role"] != "user" for m in out[2:])
    tc = next(m for m in out if m.get("tool_calls"))["tool_calls"][0]
    assert tc["type"] == "function" and isinstance(tc["function"]["arguments"], str)
    assert json.loads(tc["function"]["arguments"])                       # the model's own JSON, unchanged
    tools = bd.openai_tools(r["tools"])
    assert tools[0]["function"]["name"] == "bash"
    count = lambda m, t, add_generation_prompt=False: len(json.dumps(m))
    full = count(out, tools)
    fitted, n, was_cut = bd.fit(out, tools, count, full - 1)
    assert was_cut and fitted[-1]["role"] == "assistant" and n <= full - 1 and fitted == out[:len(fitted)]
    same, n2, cut2 = bd.fit(out, tools, count, full)
    assert not cut2 and same == out
    d = bd.deserialize(out)
    assert isinstance(next(m for m in d if m.get("tool_calls"))["tool_calls"][0]["function"]["arguments"], dict)


def test_check_rollouts():
    r = cr.check(ROW, lite={"ml-clustering-algorithm"})
    assert r["accepted"], r["reasons"]
    bad = dict(ROW, task="ml-clustering-algorithm")
    assert not cr.check(bad, lite={"ml-clustering-algorithm"})["accepted"]
    t = json.loads(json.dumps(ROW["trace"]))
    t["metrics"]["time_used_frac"] = 0.4
    assert "time used 0.4" in cr.check(dict(ROW, trace=t), lite=set())["reasons"]


def test_behaviour_summary():
    s = behaviour.summarise(ROW)
    assert s["full_evals"] == 1 and s["scored_evals"] == 1 and s["forecast_first"] == 1.0 and s["reflect_after"] == 1.0
    assert s["flushes"] == 1 and s["forecasts"] == 1 and s["reflections"] == 1


def test_cut_at_repeated_submit():
    s0 = sg.segments_of(ROW)[0]["messages"]
    loop = s0 + [a("Submit again.", call("submit", "s2", path=".")), tool("s2", "[harness] Submission recorded."),
                 a("And again.", call("submit", "s3", path="."))]
    cut, k = sg.cut_at_repeated_submit(loop)
    assert k == len(s0) and cut == s0
    same, k2 = sg.cut_at_repeated_submit(s0)
    assert k2 is None and same == s0


def test_student_prompt_swap_in_the_dataset_builder():
    """The forced task prompt's rules block becomes the tools-offered text in every user message (Nov 26)."""
    import build_sft_dataset as bd
    from time_aware import forcing
    old, new = bd.prompt_swap("eval_mlsbench_forcing_v5d.toml")
    assert old.startswith(forcing.RULES_HEADER) and "must call `flush(summary)`" in old and "`reflect(note)`" in new
    task = "## Task\nDo X.\n\n## Working Schedule\nTools for planning your experiments:\n- a" + old + "\n\n## Submitting\n..."
    msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": task},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": task + "\nYour summary: tried A."}]
    assert bd.swap_prompt(msgs, old, new)
    assert all("enforces this schedule" not in m["content"] for m in msgs if m["role"] == "user")
    assert msgs[1]["content"].count("`reflect(note)`") == 1 and "Your summary: tried A." in msgs[3]["content"]
    assert not bd.swap_prompt([{"role": "user", "content": "no rules here"}], old, new)


def test_cut_before_malformed_tool_call():
    """A segment is cut before the first assistant turn whose tool-call arguments are not valid JSON (Nov 30)."""
    import build_sft_dataset as bd
    call = lambda i, args: {"role": "assistant", "content": "",
                            "tool_calls": [{"id": i, "type": "function", "function": {"name": "bash", "arguments": args}}]}
    good, bad = call("1", '{"cmd": "ls"}'), call("2", '{"cmd": "ls')
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, good,
            {"role": "tool", "content": "x", "tool_call_id": "1"}, bad]
    out, cut = bd.cut_at_bad_tool_call(msgs)
    assert cut and out == msgs[:3]
    assert bd.cut_at_bad_tool_call(msgs[:4]) == (msgs[:4], False)


def test_causal_rewriter_hides_later_messages():
    """--causal (Dec 1): reads, searches, edits, the card and notes stop at the horizon (the current chunk's end)."""
    s0 = sg.segments_of(ROW)[0]
    msgs = json.loads(json.dumps(s0["messages"]))
    n = len(msgs)
    sess = cw.ChunkSession(msgs, s0["forced"], causal=True)
    sess.horizon = 1
    assert "not visible" in sess.t_read(2, n - 1)
    assert sess.t_edit(n - 1, "reasoning", "x", "y").startswith("refused: message")
    assert sess.t_delete_message(n - 1).startswith("refused: message")
    assert all(int(h[1:].split("]")[0]) <= 1 for h in sess.t_search(".").splitlines() if h.startswith("["))
    sess.t_note("seen at horizon 1")
    sess.horizon = n - 1
    sess.t_note("written after the whole segment")
    sess.horizon = 1
    card = sess.card((0, 1), 1, 0, 2)
    assert "seen at horizon 1" in card and "written after the whole segment" not in card
    assert "later messages are hidden" in card
    assert all(f"[{f['index']}]" not in card for f in s0["forced"] if f["index"] > 1)
    plain = cw.ChunkSession(json.loads(json.dumps(s0["messages"])), s0["forced"])
    assert "not visible" not in plain.t_read(0, n - 1)   # the default mode is unchanged
