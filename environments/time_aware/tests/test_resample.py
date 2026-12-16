"""Harness Forcing by resampling (Nov 22; infra/time_aware/verifiers_resample.patch): a full evaluation requested
without a forecast is discarded with its turn and the model is asked again forcing `forecast`; a text-only reply is
discarded and sampled again (vLLM's streaming parser for tool_choice="required" crashes). Discarded turns never enter the conversation, the clock or the
training segments.

    python -m pytest tests/test_resample.py -q
"""

import asyncio
import json
import types

import pytest

from time_aware import clock as ck
from time_aware.servers.time_tools import FORCE_TOOL, RESAMPLE, TimeTools, TimeToolsConfig

core = pytest.importorskip("verifiers.v1.harnesses.utils.core")
needs_patch = pytest.mark.skipif(not hasattr(core, "RESAMPLE_PREFIX"), reason="verifiers_resample.patch not applied")


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ the harness loop

def _msg(content="", calls=()):
    tcs = [types.SimpleNamespace(id=f"c{n}_{name}", function=types.SimpleNamespace(name=name, arguments=json.dumps(a)))
           for n, (name, a) in enumerate(calls)]

    def dump(exclude_none=True):
        d = {"role": "assistant", "content": content}
        if tcs:
            d["tool_calls"] = [{"id": t.id, "type": "function",
                                "function": {"name": t.function.name, "arguments": t.function.arguments}} for t in tcs]
        return d
    return types.SimpleNamespace(tool_calls=tcs or None, model_dump=dump, content=content)


class FakeCompactor:
    enabled, threshold = False, None

    def __init__(self, replies):
        self.replies, self.choices = list(replies), []
        self.tools = [{"type": "function", "function": {"name": n}} for n in ("run_job", "forecast", "clock")]

    async def complete(self, messages, tool_choice=None):
        self.choices.append(tool_choice)
        m = self.replies.pop(0)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=m)]), messages

    def reached(self, completion, tokens):
        return False


def _loop(monkeypatch, replies, results, resample_on_text=1):
    monkeypatch.setattr(core, "RESAMPLE_ON_TEXT", resample_on_text)
    monkeypatch.setattr(core, "CONTINUE_MAX", 0)
    calls = []

    async def fake_mcp(servers, dispatch, name, args):
        calls.append(name)
        return results[name].pop(0)
    # core.py is a bundled script: the harness concatenates compaction.py and mcp.py into it, so as a module it lacks
    # their names; provide them as the bundle does
    from verifiers.v1.harnesses.utils import compaction
    for n in ("bound_tool_message", "estimated_tokens", "compactable", "is_context_overflow"):
        monkeypatch.setattr(core, n, getattr(compaction, n), raising=False)
    monkeypatch.setattr(core, "call_mcp", fake_mcp, raising=False)
    comp = FakeCompactor(replies)
    msgs = [{"role": "user", "content": "task"}]
    args = types.SimpleNamespace(tool_interception_url="", bash=False, edit=False, search=False, api_key="")
    final = run(_run(core.run_chat_loop(args, comp, msgs, {"run_job": 1, "forecast": 1, "clock": 1}, {}, None), msgs))
    return comp, calls, final


async def _run(coro, msgs):
    await coro
    return msgs


@needs_patch
def test_forecast_first_and_text_only_replies_are_resampled(monkeypatch):
    queued = "Queued: this full evaluation runs right after your forecast." + FORCE_TOOL.format("forecast") + RESAMPLE.format("forecast")
    comp, calls, msgs = _loop(monkeypatch, [
        _msg(calls=[("run_job", {}), ("clock", {})]),   # asks for a full eval without a forecast: discarded
        _msg(calls=[("forecast", {"job": "eval", "low_minutes": 5, "high_minutes": 15})]),
        _msg("I think I am done."),                     # text-only: discarded
        _msg(calls=[("run_job", {})]),                  # its own decision after the forecast
        _msg("Done."), _msg("Really done."),            # text-only twice in a row: the second ends the run
    ], {"run_job": [queued, "This full job took 9m."], "forecast": ["Forecast recorded."], "clock": ["[clock]"]})
    fc = {"type": "function", "function": {"name": "forecast"}}
    assert comp.choices == [None, fc, None, None, None, None]   # text-only replies are sampled again, never "required"
    assert calls == ["run_job", "forecast", "run_job"]           # the discarded turn's clock call never ran
    roles = [(m["role"], m.get("content", "")[:20]) for m in msgs]
    assert roles[0] == ("user", "task")
    assert [m["tool_calls"][0]["function"]["name"] for m in msgs if m.get("tool_calls")] == ["forecast", "run_job"]
    assert not any("Queued" in str(m.get("content")) or "I think I am done" in str(m.get("content")) for m in msgs)
    assert msgs[-1]["content"] == "Really done." and not any(m["role"] == "user" for m in msgs[1:])


@needs_patch
def test_resample_on_a_later_call_falls_back_to_the_queue(monkeypatch):
    queued = "Queued: this full evaluation runs right after your forecast." + FORCE_TOOL.format("forecast") + RESAMPLE.format("forecast")
    comp, calls, msgs = _loop(monkeypatch, [
        _msg(calls=[("clock", {}), ("run_job", {})]),    # run_job is the 2nd call: the clock call already ran
        _msg(calls=[("forecast", {"job": "eval", "low_minutes": 5, "high_minutes": 15})]),
        _msg("ok"),
    ], {"run_job": [queued], "forecast": ["Forecast recorded."], "clock": ["[clock]"]}, resample_on_text=0)
    assert comp.choices[1] == {"type": "function", "function": {"name": "forecast"}}   # the force-tool fallback
    kept = [m for m in msgs if m["role"] == "tool"]
    assert any(m["content"].startswith("Queued:") and "TA_RESAMPLE" not in m["content"] and "TA_FORCE" not in m["content"]
               for m in kept)
    assert calls == ["clock", "run_job", "forecast"]


# ------------------------------------------------------------------ the toolset and the task hooks

def _task():
    from time_aware.state import ClockState
    from time_aware.taskset import TimeAwareConfig, TimeAwareData, TimeAwareTask
    theta = ck.TimeModel(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, real_time=True).to_dict()
    data = TimeAwareData(prompt="task", problem={"id": "s", "domain": "mlsbench"}, budget_s=18000.0, lam=0.0,
                         theta=theta, id="s", name="s")
    return TimeAwareTask(data, TimeAwareConfig().task), types.SimpleNamespace(
        state=ClockState(budget_s=18000.0, theta=theta), calls=[], nodes=[])


def _req(last_tool):
    import verifiers.v1 as vf
    return vf.Request(messages=[
        vf.UserMessage(content="task"),
        vf.AssistantMessage(content="", tool_calls=[vf.ToolCall(id="c1", name="clock", arguments="{}")]),
        vf.ToolMessage(tool_call_id="c1", content=last_tool)])


def test_a_discarded_queued_turn_clears_the_queue():
    task, trace = _task()
    st = trace.state
    st.queued_job = {"settings": None}
    task._clear_stale_queue(_req("Queued: this full evaluation runs right after your forecast. [clock] used 1m"), trace)
    assert st.queued_job is not None                         # the queue fallback: the notice is in the context
    task._clear_stale_queue(_req(""), trace)
    assert st.queued_job is not None                         # a tool call about to run, not a model request
    task._clear_stale_queue(_req("[clock] used 2m"), trace)
    assert st.queued_job is None and st.n_resampled_forecasts == 1   # discarded: the model calls run_job itself


def test_discarded_calls_are_off_the_clock():
    from time_aware.state import ClockState
    from time_aware.taskset import TimeAwareTask, _discarded_calls
    call = lambda a, b, node, tok=100: types.SimpleNamespace(time=types.SimpleNamespace(start=a, end=b), node=node,
                                                             usage=types.SimpleNamespace(completion_tokens=tok))
    node = lambda parent: types.SimpleNamespace(parent=parent)
    # nodes: 0 user; 1 a1 (parent 0); 2 tool (parent 1); 3 discarded (parent 2); 4 resampled (parent 2)
    nodes = [node(None), node(0), node(1), node(2), node(2)]
    calls = [call(0.0, 10.0, 1), call(20.0, 50.0, 3), call(50.0, 60.0, 4)]
    trace = types.SimpleNamespace(calls=calls, nodes=nodes)
    assert _discarded_calls(trace) == {1}
    real = ck.TimeModel(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, real_time=True).to_dict()
    trace.state = ClockState(budget_s=3600.0, theta=real)
    agent, shell = TimeAwareTask._clock_parts(trace)
    assert agent == pytest.approx(20.0) and agent + shell == pytest.approx(60.0 - 30.0)   # the 30 s resampled call is excluded
    sim = ck.TimeModel(1000.0, 0.0, 0.0, 0.0, 1.0, 5.0).to_dict()   # 1 s per token, 5 s per call, scale 1000
    trace.state = ClockState(budget_s=3600.0, theta=sim, shell_restrict=True, shell_allowance_s=0.0)
    agent, shell = TimeAwareTask._clock_parts(trace)
    assert agent == pytest.approx(2 * 100 + 2 * 5)            # two kept calls
    assert shell == pytest.approx(10.0)                       # the gap 10..20 only; the discarded call is not a gap


@pytest.mark.parametrize("name", ["eval_mlsbench_forcing_v5d.toml", "eval_mlsbench_forcing_v5d_q38.toml"])
def test_v5d_configs_load(name):
    import re
    import tomllib
    from pathlib import Path
    text = (Path(__file__).parents[1] / "configs" / name).read_text()
    cfg = tomllib.loads(re.sub(r"=\s*\$\{\w+\}", "= 1", text))   # unquoted placeholders are filled in at launch
    src = cfg["source"][0]["env"]
    tools = TimeToolsConfig(**src["taskset"]["tools"])
    assert tools.force_judge_since_restart and tools.force_forecast_resample and tools.force_forecast_live
    assert src["agent"]["harness"]["env"]["TA_RESAMPLE_ON_TEXT"] == "5"
    if "q38" in name:
        assert cfg["sampling"]["presence_penalty"] == 0.0
