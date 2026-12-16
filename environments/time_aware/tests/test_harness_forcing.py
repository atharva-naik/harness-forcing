"""Harness Forcing (time_aware/forcing.py and its wiring in the toolset), offline: the official
MLS-Bench evaluation is stubbed, so no MLS-Bench clone, apptainer or GPU is needed.

    python -m pytest tests/test_harness_forcing.py -q
"""

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from time_aware import clock as ck
from time_aware import forcing
from time_aware import prompts
from time_aware.domains import mlsbench as mb
from time_aware.servers.time_tools import FLUSH_MARKER, TimeTools, TimeToolsConfig

PROBLEM = {"id": "stub-task", "verifier_timeout_s": 3600, "visible": ["a", "b"], "hidden": ["h"]}
PROGRAM = json.dumps({"files": {"pkg/solution.py": base64.b64encode(b"print('best')\n").decode()},
                      "deleted": [], "skipped": []})


def _tools(tmp_path, monkeypatch, scores, charged_s=600.0, violations=None, **cfg):
    """A toolset on MLS-Bench whose evaluations return `scores` in order (same charge each)."""
    calls = []
    it = iter(scores)

    def run_full_job(p, ws, timeout_s, settings=None):
        calls.append(settings)
        s = next(it)
        return {"ran": True, "charged_s": charged_s, "real_s": charged_s, "visible_score": s,
                "metrics": {"m": s}, "violations": violations or [], "settings": settings or p["visible"],
                "subset": settings is not None,
                "steps": {"guard": {"rc": 1 if violations else 0}, "evals": {"rc": 0}}}

    monkeypatch.setattr(mb, "task_of", lambda tid: tid)
    monkeypatch.setattr(mb, "load_problem", lambda task: dict(PROBLEM))
    monkeypatch.setattr(mb, "snapshot_solution", lambda p, ws: PROGRAM)
    monkeypatch.setattr(mb, "run_full_job", run_full_job)
    tools = TimeTools(TimeToolsConfig(**cfg))
    st = tools.state
    st.domain, st.task_id, st.budget_s, st.host_workdir = "mlsbench", "stub-task", 5 * 3600.0, str(tmp_path)
    st.runtime_type, st.workdir = "subprocess", str(tmp_path)
    st.theta = ck.TimeModel(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, real_time=True).to_dict()
    return tools, calls


def _registered(cfg: TimeToolsConfig) -> dict[str, str]:
    seen = {}

    class MCP:
        def add_tool(self, fn, name, description):
            seen[name] = description
    TimeTools(cfg).register(MCP())
    return seen


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ defaults change nothing

def test_defaults_register_the_same_tools():
    names = _registered(TimeToolsConfig())
    assert set(names) == {"run_job", "clock", "forecast", "submit"}
    assert "settings" not in names["run_job"] and "based_on" not in names["forecast"]
    assert not forcing.any_new(TimeToolsConfig())
    assert forcing.prompt_section(TimeToolsConfig(), PROBLEM) is None


def test_switches_register_the_variants():
    names = _registered(TimeToolsConfig(experiment_tool=True, settings_subset=True, forecast_ledger=True,
                                        force_flush_after_evals=3))
    assert set(names) == {"run_job", "clock", "forecast", "submit", "run_experiment", "flush"}
    assert "settings" in names["run_job"] and "based_on" in names["forecast"]


def test_default_mlsbench_job_has_no_forcing_lines(tmp_path, monkeypatch):
    tools, calls = _tools(tmp_path, monkeypatch, [0.4])
    out = run(tools.run_job(command="evaluate"))
    assert forcing.TAG not in out and calls == [None] and tools.state.ledger == []


# ------------------------------------------------------------------ settings subset

def test_check_settings():
    assert mb.check_settings(PROBLEM, None) == (None, None)
    assert mb.check_settings(PROBLEM, ["b"]) == (["b"], None)
    assert mb.check_settings(PROBLEM, ["b", "a"]) == (None, None)       # all visible = a full job
    assert mb.check_settings(PROBLEM, "a") == (["a"], None)
    sel, err = mb.check_settings(PROBLEM, ["h"])                          # hidden settings are refused
    assert sel is None and "Unknown setting" in err


def test_subset_job_is_recorded_but_not_counted(tmp_path, monkeypatch):
    tools, calls = _tools(tmp_path, monkeypatch, [0.2, 0.4], settings_subset=True, force_status=True)
    st = tools.state
    out = run(tools.run_job_settings(command="evaluate", settings=["a"]))
    assert calls == [["a"]] and st.jobs[0]["mode"] == "subset" and st.n_full_eval == 0 and st.best_visible < 0
    assert "This subset job took" in out
    reg = [json.loads(l) for l in (tmp_path / ".taskkit" / "registry.jsonl").read_text().splitlines()]
    assert reg[0]["mode"] == "subset"   # never a fallback or auto-submit candidate (those take "full")
    out = run(tools.run_job_settings(command="evaluate", settings=["zzz"]))
    assert "Unknown setting" in out and len(st.jobs) == 1                # nothing ran, nothing charged
    run(tools.run_job_settings(command="evaluate"))
    assert st.n_full_eval == 1 and st.best_visible == pytest.approx(0.4)  # the refused call ran nothing
    assert [e["kind"] for e in st.ledger] == ["official", "official"] and st.ledger[0]["subset"]


def test_format_job_result_names_the_subset():
    rec = {"ran": True, "metrics": {"m": 1}, "visible_score": 0.5, "settings": ["a"], "subset": True}
    assert "official score over the settings you ran (a): 0.5000" in mb.format_job_result(rec)
    rec.update(subset=False)
    assert "official score over the visible settings: 0.5000" in mb.format_job_result(rec)


# ------------------------------------------------------------------ best candidate and plateau

def test_best_files_and_status(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.3, 0.5], force_status=True)
    out = run(tools.run_job(command="evaluate"))
    assert "Best valid visible score: 0.3000 (job 0" in out
    out = run(tools.run_job(command="evaluate"))
    assert "Best valid visible score: 0.5000 (job 1" in out and "Full evaluations take about 10 min" in out
    best = tmp_path / ".taskkit" / "best"
    assert (best / "files" / "pkg" / "solution.py").read_text() == "print('best')\n"
    assert json.loads((best / "info.json").read_text())["job"] == 1


def test_plateau_forces_a_flush(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.5, 0.502, 0.4, 0.6], force_status=True,
                      force_flush_after_evals=3, force_flush_grace=2)
    st = tools.state
    for _ in range(3):
        run(tools.run_job(command="evaluate"))
    assert not st.flush_required and st.jobs_since_improvement == 2   # 0.502 is within the margin...
    assert st.best_visible == pytest.approx(0.502)                      # ...but still the best candidate
    out = run(tools.run_job(command="evaluate"))
    assert st.flush_required and "Call flush(summary) now" in out
    # the time tools refuse until the agent flushes; then the harness flushes for it
    r1 = run(tools.run_job(command="evaluate"))
    r2 = run(tools.submit(path="."))
    assert "Refused: call flush" in r1 and "Refused: call flush" in r2 and len(st.jobs) == 4
    r3 = run(tools.clock())
    assert r3.startswith(FLUSH_MARKER) and "the harness flushed for you" in r3
    assert "Results ledger (4 entries)" in r3 and "Best valid visible score so far: 0.5020 (job 2)" in r3
    assert st.n_forced_flushes == 1 and not st.flush_required and len(st.flush_log) == 1


def test_agent_flush_counts_as_the_forced_one(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.5, 0.5, 0.5], force_flush_after_evals=2,
                      force_flush_min_minutes=15)
    st = tools.state
    for _ in range(3):
        run(tools.run_job(command="evaluate"))
    assert st.flush_required      # 2 without improvement and 20 min since the best (2 x 10-min jobs)
    out = run(tools.flush(summary="tried X; next try Y"))
    assert out.startswith(FLUSH_MARKER) and "tried X; next try Y" in out and "Your summary" in out
    assert st.n_forced_flushes == 1 and not st.flush_required


def test_no_forced_flush_without_minutes_or_room(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5] * 4, force_flush_after_evals=2, force_flush_min_minutes=60)
    for _ in range(4):
        run(tools.run_job(command="evaluate"))
    assert not tools.state.flush_required                                # only 30 min since the best
    tools, _ = _tools(tmp_path, monkeypatch, [0.5] * 3, charged_s=5000.0, force_flush_after_evals=2)
    for _ in range(3):
        run(tools.run_job(command="evaluate"))
    st = tools.state
    assert st.jobs_since_improvement == 2 and not st.flush_required        # 1 h left < 2 x 83-min evals


def test_violations_do_not_become_the_best(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.9], violations=["bad edit"], force_status=True)
    out = run(tools.run_job(command="evaluate"))
    st = tools.state
    assert st.best_visible < 0 and st.n_full_eval == 1 and st.n_full_valid == 0
    assert "No valid full evaluation yet" in out and not (tmp_path / ".taskkit" / "best").exists()


# ------------------------------------------------------------------ submit gate

def test_submit_gate(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.3, 0.4, 0.5], charged_s=3000.0,
                      force_submit_min_evals=2, force_submit_min_frac=0.3)
    st = tools.state
    out = run(tools.submit(path="."))
    assert "Submit refused" in out and "0 of 2 valid full evaluations" in out and st.submitted is None
    run(tools.run_job(command="evaluate"))
    run(tools.run_job(command="evaluate"))      # 2 evals, 100 min of 300 used: 33% >= 30%
    out = run(tools.submit(path="."))
    assert out.startswith("Submitted your workspace") and st.n_submit_refused == 1


def test_submit_accepted_when_no_time_for_another_eval(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.3], charged_s=9000.0, force_submit_min_evals=5)
    run(tools.run_job(command="evaluate"))      # one 150-min eval; 150 min left < 1.2 x 150
    ok, why = forcing.submit_allowed(tools.state, tools.config)
    assert ok and "no time" in why


# ------------------------------------------------------------------ forecast and experiments

def test_forecast_ledger_and_feedback(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.45], forecast_ledger=True)
    st = tools.state
    forcing.add_ledger(st, kind="experiment", purpose="1 epoch", scale=0.1, minutes=1.2, rc=0,
                       metrics={"acc": 0.7})
    out = run(tools.forecast_ledger_tool(job="full eval", low_minutes=8, high_minutes=15,
                                         expected_score=0.5, based_on=[0]))
    assert "Results ledger (1 entries)" in out and "imply a full-scale run of 12.0 min" in out
    out = run(tools.run_job(command="evaluate"))
    assert "Your forecast for this job: 8-15 min, visible score 0.5" in out
    assert "Actual: 10.0 min (inside your range), visible score 0.4500 (error -0.0500)" in out
    assert st.forecasts[0]["actual_min"] == pytest.approx(10.0) and st.pending_forecast is None


def test_run_experiment_records_metrics(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [], experiment_tool=True)
    st = tools.state
    out = run(tools.run_experiment(command="echo hello; echo 'METRIC acc=0.75'; echo 'METRIC loss = 1e-3'",
                                   purpose="smoke at 10%", scale=0.1, timeout_minutes=1))
    assert "exit code 0" in out and "Recorded as ledger #0: acc=0.75, loss=0.001" in out
    e = st.ledger[0]
    assert e["kind"] == "experiment" and e["scale"] == 0.1 and e["metrics"] == {"acc": 0.75, "loss": 0.001}
    assert st.jobs_s > 0 and st.jobs == []      # charged, but not an official job
    out = run(tools.run_experiment(command="sleep 30", timeout_minutes=0.01))   # clamped to 10 s
    assert "stopped: timeout_minutes reached" in out and st.ledger[1]["timed_out"]


# ------------------------------------------------------------------ reminders and prompt

def _st(**kw):
    base = dict(flush_required=False, used_s=0.0, budget_s=18000.0, last_nudge_used_s=-1e9, n_full_eval=0,
                best_visible=-1.0, best_job=-1, full_eval_s=[])
    base.update(kw)
    ns = SimpleNamespace(**base)
    ns.left_s = max(0.0, ns.budget_s - ns.used_s)
    return ns


def test_harness_lines_nudge_and_finalize():
    cfg = TimeToolsConfig(force_eval_nudge_frac=0.1, force_finalize=True)
    st = _st(used_s=1000.0)
    assert forcing.harness_lines(st, cfg) == []                          # 6% used
    st = _st(used_s=2000.0)
    lines = forcing.harness_lines(st, cfg)
    assert len(lines) == 1 and "without a full official evaluation" in lines[0]
    st.left_s = st.budget_s - st.used_s
    assert forcing.harness_lines(st, cfg) == []                          # throttled
    st = _st(used_s=17000.0, n_full_eval=3, best_visible=0.4, best_job=2, full_eval_s=[900.0])
    lines = forcing.harness_lines(st, cfg)
    assert len(lines) == 1 and lines[0].startswith("[harness] Finalize") and ".taskkit/best/files/" in lines[0]
    st = _st(flush_required=True)
    assert "Call flush(summary) now" in forcing.harness_lines(st, cfg)[0]


def test_prompt_section_lists_every_rule():
    cfg = TimeToolsConfig(experiment_tool=True, settings_subset=True, forecast_ledger=True,
                          force_submit_min_evals=3, force_submit_min_frac=0.8, force_status=True,
                          force_eval_nudge_frac=0.1, force_flush_after_evals=4, force_flush_min_minutes=30,
                          force_finalize=True)
    text = forcing.prompt_section(cfg, PROBLEM)
    for s in ("run_experiment(", "settings=[...]", "`a`, `b`", "based_on", "at least 3 valid full evaluations",
              "at least 80% of your time", "If 4 full evaluations in a row", "at least 30 min",
              "reminds you", "finalize"):
        assert s in text, s
    assert "`h`" not in text                                             # hidden settings are never named
    tb = prompts.time_budget(18000, 0.0, flush_tool=True, mlsbench=True)
    assert prompts.FLUSH_LINE_MLSBENCH in tb and "experiments.jsonl" not in tb


def test_parse_metrics():
    assert forcing.parse_metrics("METRIC a=1\nnoise METRIC b=2\n  METRIC c = -3.5e-2 \nMETRIC a=4") == \
        {"a": 4.0, "c": -0.035}


# ------------------------------------------------------------------ the tool-result hook

def _hook_task(clock: bool, forcing_cfg: dict):
    import types

    from time_aware.state import ClockState
    from time_aware.taskset import TimeAwareConfig, TimeAwareData, TimeAwareTask
    theta = ck.TimeModel(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, real_time=True).to_dict()
    data = TimeAwareData(prompt="task", problem={"id": "stub", "domain": "mlsbench"}, budget_s=18000.0, lam=0.0,
                         theta=theta, id="stub", name="stub", clock_in_tool_results=clock, forcing=forcing_cfg)
    task = TimeAwareTask(data, TimeAwareConfig().task)
    st = ClockState(budget_s=18000.0, lam=0.0, theta=theta)
    return task, types.SimpleNamespace(state=st, calls=[])


def _request(content):
    import verifiers.v1 as vf
    return vf.Request(messages=[
        vf.UserMessage(content="task"),
        vf.AssistantMessage(content="", tool_calls=[vf.ToolCall(id="c1", name="bash", arguments="{}")]),
        vf.ToolMessage(tool_call_id="c1", content=content)])


def test_hook_clock_only_is_unchanged(monkeypatch):
    task, trace = _hook_task(True, {})
    monkeypatch.setattr(type(task), "_recompute_clock", classmethod(lambda cls, tr: None))
    out = run(task.clock_in_tool_results(_request("ls output"), trace))
    assert out.messages[-1].content.startswith("ls output\n[clock] used ") and forcing.TAG not in out.messages[-1].content
    assert run(task.clock_in_tool_results(_request("done. [clock] used 1m"), trace)) is None
    assert run(task.clock_in_tool_results(_request(""), trace)) is None
    task, trace = _hook_task(False, {})
    assert run(task.clock_in_tool_results(_request("ls output"), trace)) is None


def test_hook_appends_harness_lines(monkeypatch):
    cfg = forcing.config_dict(TimeToolsConfig(force_eval_nudge_frac=0.1))
    task, trace = _hook_task(True, cfg)
    monkeypatch.setattr(type(task), "_recompute_clock", classmethod(lambda cls, tr: None))
    trace.state.agent_s = 3600.0                                          # 20% used, no full evaluation
    out = run(task.clock_in_tool_results(_request("ls output"), trace)).messages[-1].content
    lines = out.splitlines()
    assert lines[0] == "ls output" and lines[1].startswith("[harness] You have used 20%") and lines[2].startswith("[clock]")
    trace.state.flush_required = True                                     # time tools already carry [clock]
    out = run(task.clock_in_tool_results(_request("result\n[clock] used 1h"), trace)).messages[-1].content
    assert out.endswith("[harness] Call flush(summary) now (plateau); other time tools are refused until you do.")
    assert run(task.clock_in_tool_results(_request("x\n[harness] already there\n[clock] y"), trace)) is None
    assert run(task.clock_in_tool_results(_request(""), trace)) is None   # never rewrite a pending call
    task, trace = _hook_task(False, cfg)                                  # forcing alone, no clock line
    monkeypatch.setattr(type(task), "_recompute_clock", classmethod(lambda cls, tr: None))
    trace.state.agent_s = 3600.0
    out = run(task.clock_in_tool_results(_request("ls output"), trace)).messages[-1].content
    assert out.startswith("ls output\n[harness] You have used 20%") and "[clock]" not in out


def test_duplicate_evaluations_are_refused(tmp_path, monkeypatch):
    tools, calls = _tools(tmp_path, monkeypatch, [0.5, 0.5, 0.6], force_dedupe_evals=True, settings_subset=True)
    st = tools.state
    run(tools.run_job_settings(command="evaluate"))
    used = st.jobs_s
    out = run(tools.run_job_settings(command="evaluate"))                 # unchanged workspace
    assert "Not run: your workspace is identical to the one evaluated in job 0 (visible score 0.5000)" in out
    assert st.jobs_s == used and len(st.jobs) == 1 and st.n_duplicate_evals_refused == 1
    run(tools.run_job_settings(command="evaluate", settings=["a"]))        # same workspace, other settings: runs
    assert len(st.jobs) == 2
    changed = json.dumps({"files": {"pkg/solution.py": base64.b64encode(b"v2\n").decode()}, "deleted": [], "skipped": []})
    monkeypatch.setattr(mb, "snapshot_solution", lambda p, ws: changed)
    run(tools.run_job_settings(command="evaluate"))                       # changed workspace: runs
    assert len(st.jobs) == 3 and calls == [None, ["a"], None]


def test_status_shows_seconds_for_short_evaluations(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.3], charged_s=12.0, force_status=True)
    out = run(tools.run_job(command="evaluate"))
    assert "Full evaluations take about 12 s;" in out


def _continue_request():
    import verifiers.v1 as vf
    return vf.Request(messages=[
        vf.UserMessage(content="task"),
        vf.AssistantMessage(content="I will keep monitoring."),
        vf.UserMessage(content=forcing.CONTINUE_MARKER + " [harness] You ended your turn without a tool call; the episode continues.")])


def test_continue_message_explains_the_gate(monkeypatch):
    cfg = forcing.config_dict(TimeToolsConfig(force_submit_min_evals=3, force_submit_min_frac=0.8))
    task, trace = _hook_task(True, cfg)
    monkeypatch.setattr(type(task), "_recompute_clock", classmethod(lambda cls, tr: None))
    trace.state.agent_s = 1980.0                                          # 11% used, no evaluations
    out = run(task.clock_in_tool_results(_continue_request(), trace)).messages[-1].content
    assert out.startswith("[harness] You ended your turn without a tool call, but the episode continues: "
                          "submit is not yet accepted (0 of 3 valid full evaluations; 11% of the required 80%")
    assert "[clock]" in out and forcing.CONTINUE_MARKER not in out and trace.state.continue_seen == [3]
    run(task.clock_in_tool_results(_continue_request(), trace))           # a retry of the same request counts once
    assert trace.state.continue_seen == [3]
    trace.state.n_full_valid, trace.state.agent_s = 3, 15000.0            # gate open
    out = run(task.clock_in_tool_results(_continue_request(), trace)).messages[-1].content
    assert out.startswith("[harness] You ended your turn without a tool call. If your solution is final, call submit now")


def test_continue_message_without_forcing(monkeypatch):
    task, trace = _hook_task(True, {})
    monkeypatch.setattr(type(task), "_recompute_clock", classmethod(lambda cls, tr: None))
    out = run(task.clock_in_tool_results(_continue_request(), trace)).messages[-1].content
    assert out.startswith("[harness] You ended your turn without a tool call. If your solution is final, call submit")


def test_repeated_outcomes_force_a_flush(tmp_path, monkeypatch):
    # 0.5 and 0.4 alternate, so evaluations 3 and 4 repeat earlier scores
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.4, 0.5, 0.4, 0.45], force_status=True,
                      force_flush_same_outcome=2)
    st = tools.state
    outs = [run(tools.run_job(command="evaluate")) for _ in range(3)]
    assert st.same_outcome_streak == 1 and not st.flush_required
    assert "matching an earlier score: 1 of 2" in outs[-1]
    out = run(tools.run_job(command="evaluate"))
    assert st.flush_required and "your last 2 full evaluations each matched the score of an earlier one" in out
    flushed = run(tools.flush(summary="try something else"))
    assert flushed.startswith(FLUSH_MARKER) and st.same_outcome_streak == 0 and st.n_forced_flushes == 1
    run(tools.run_job(command="evaluate"))                                  # a new outcome after the restart
    assert st.same_outcome_streak == 0 and not st.flush_required


def test_distinct_outcomes_never_trigger_the_repeat_rule(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.49, 0.48, 0.47, 0.46], force_flush_same_outcome=2)
    for _ in range(5):
        run(tools.run_job(command="evaluate"))
    assert tools.state.same_outcome_streak == 0 and not tools.state.flush_required


def test_near_repeats_count_within_the_score_tolerance(tmp_path, monkeypatch):
    # micro-tweaks of one idea (the Nov 20 smoke: 0.5516, 0.5540, 0.5556) count as the same outcome at 0.005
    tools, _ = _tools(tmp_path, monkeypatch, [0.5516, 0.5540, 0.5556, 0.62], force_flush_same_outcome=3,
                      force_same_outcome_tol=0.005)
    st = tools.state
    for _ in range(3):
        run(tools.run_job(command="evaluate"))
    assert st.same_outcome_streak == 2 and not st.flush_required
    run(tools.run_job(command="evaluate"))                                   # a real change resets the streak
    assert st.same_outcome_streak == 0


def test_prompt_states_both_plateau_rules():
    cfg = TimeToolsConfig(force_flush_same_outcome=3, force_flush_after_evals=8)
    text = forcing.prompt_section(cfg, PROBLEM)
    assert "3 full evaluations in a row each score within 1e-06 of an earlier evaluation" in text
    assert "8 full evaluations in a row do not improve" in text and " min have passed" not in text


def test_work_based_gate_ignores_waiting(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6], force_submit_min_evals=3,
                      force_submit_after_plateaus=1, force_flush_same_outcome=2)
    st = tools.state
    for _ in range(3):
        run(tools.run_job(command="evaluate"))
    st.agent_s = 15000.0                                                   # waiting: 80%+ of the budget used
    ok, why = forcing.submit_allowed(st, tools.config)
    assert not ok and "0 of 1 forced restarts used" in why
    assert st.flush_required                                               # 0.5 three times: plateau
    run(tools.flush(summary="next idea"))
    st.agent_s = 0.0
    run(tools.run_job(command="evaluate"))                                 # 0.6: a new outcome
    ok, why = forcing.submit_allowed(st, tools.config)
    assert not ok and "has not plateaued yet" in why
    run(tools.run_job(command="evaluate")); run(tools.run_job(command="evaluate"))   # 0.6 twice more
    assert forcing.submit_allowed(st, tools.config)[0]                     # restart used, plateaued again


# ----------------------------------------------------------------------------- plateau judge

def _prog(text: str) -> str:
    return json.dumps({"files": {"pkg/solution.py": base64.b64encode(text.encode()).decode()}, "deleted": [],
                       "skipped": []})


def test_judge_code_diff_counts_changed_lines():
    from time_aware import judge
    diff, n = judge.code_diff(_prog("a = 1\nb = 2\n"), _prog("a = 1\nb = 3\n"))
    assert n == 2 and "-b = 2" in diff and "+b = 3" in diff
    assert judge.code_diff(_prog("x\n"), _prog("x\n")) == ("(no change to the edited files)", 0)


def test_judge_parse_verdict():
    from time_aware import judge
    assert judge.parse_verdict('{"verdict": "plateaued", "reason": "only lr tweaks"}') == ("plateaued", "only lr tweaks")
    assert judge.parse_verdict('<think>hmm</think> {"verdict": "Progressing", "reason": "new model"}')[0] == "progressing"
    assert judge.parse_verdict("no idea") == (None, "")


def _judge_request(n_evals: int):
    import verifiers.v1 as vf
    msgs = [vf.UserMessage(content="task")]
    for i in range(n_evals):
        for t in range(7):   # 7 turns before each evaluation; the judge sees the last 5
            msgs.append(vf.AssistantMessage(content=f"eval{i} turn{t}", reasoning_content=f"thinking {i}.{t}",
                                            tool_calls=[vf.ToolCall(id=f"b{i}{t}", name="bash", arguments='{"cmd": "ls"}')]))
            msgs.append(vf.ToolMessage(tool_call_id=f"b{i}{t}", content="ok"))
        msgs.append(vf.AssistantMessage(content="", tool_calls=[vf.ToolCall(id=f"j{i}", name="run_job", arguments="{}")]))
        msgs.append(vf.ToolMessage(tool_call_id=f"j{i}", content=f"Visible score 0.5\nThis full job took 10m. [clock] used {i}h"))
    return vf.Request(messages=msgs)


def test_judge_windows_show_the_last_turns_before_each_eval():
    from time_aware import judge
    w = judge.eval_windows(_judge_request(4).messages, k=3, turns=5)
    assert len(w) == 3 and "eval1 turn2" in w[0]["turns"] and "eval1 turn1" not in w[0]["turns"]
    assert "[calls run_job]" in w[2]["turns"] and "This full job took" in w[2]["result"]


def test_judge_forces_a_flush_and_pauses_the_clock(tmp_path, monkeypatch):
    from time_aware import judge
    seen = {}

    async def fake_ask(base_url, model, messages, samples, max_tokens, timeout_s):
        seen["prompt"] = messages[-1]["content"]
        seen["system"] = messages[0]["content"]
        return {"plateaued": True, "reason": "You are only nudging the learning rate.", "verdicts": []}

    monkeypatch.setattr(judge, "ask", fake_ask)
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.51, 0.505, 0.6], force_status=True, force_judge=True,
                      force_judge_min_evals=3, force_flush_after_evals=8)
    st = tools.state
    task, trace = _hook_task(True, forcing.config_dict(tools.config))
    trace.state = st
    outs = [run(tools.run_job(command="evaluate")) for _ in range(2)]
    assert st.judge_pending is None and "reviewer: starts at your 3rd" in outs[-1]
    out = run(tools.run_job(command="evaluate"))
    assert st.judge_pending == 2 and "reviewer: reviewing this evaluation" in out
    req = _judge_request(3)
    req.messages[-1] = req.messages[-1].model_copy(update={"content": out})
    res = run(task.clock_in_tool_results(req, trace))
    text = res.messages[-1].content
    assert "Plateau: a reviewer of your last 3 evaluations judged that you have plateaued: You are only nudging" in text
    assert st.flush_required and st.judge_pending is None and len(st.judge_log) == 1 and st.paused_s >= 0
    assert "impatient" in seen["system"] and "changed lines" in seen["prompt"] and "0.5000, 0.5100, 0.5050" in seen["prompt"]
    run(tools.flush(summary="switch models"))
    assert st.full_since_flush == 0 and st.judge_why == "" and not st.flush_required


def test_judge_progressing_does_nothing_and_errors_are_ignored(tmp_path, monkeypatch):
    from time_aware import judge
    answers = iter([{"plateaued": False, "reason": "new idea", "verdicts": []}, RuntimeError("server down")])

    async def fake_ask(*a, **k):
        x = next(answers)
        if isinstance(x, Exception):
            raise x
        return x

    monkeypatch.setattr(judge, "ask", fake_ask)
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.4, 0.3, 0.2, 0.1], force_judge=True, force_judge_min_evals=1)
    st = tools.state
    task, trace = _hook_task(True, forcing.config_dict(tools.config))
    trace.state = st
    for _ in range(2):
        out = run(tools.run_job(command="evaluate"))
        req = _judge_request(1)
        req.messages[-1] = req.messages[-1].model_copy(update={"content": out})
        run(task.clock_in_tool_results(req, trace))
    assert not st.flush_required and len(st.judge_log) == 2 and st.judge_log[1]["error"].startswith("RuntimeError")


def test_paused_time_is_not_charged():
    import types

    from time_aware.state import ClockState
    from time_aware.taskset import TimeAwareTask
    theta = ck.TimeModel(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, real_time=True).to_dict()
    st = ClockState(budget_s=18000.0, theta=theta)
    call = lambda a, b: types.SimpleNamespace(time=types.SimpleNamespace(start=a, end=b), usage=None)
    trace = types.SimpleNamespace(state=st, calls=[call(0.0, 10.0), call(100.0, 110.0)])
    assert TimeAwareTask._clock_parts(trace) == (20.0, 90.0)
    st.paused_s = 30.0
    assert TimeAwareTask._clock_parts(trace) == (20.0, 60.0)


def test_prompt_states_the_judge_rule():
    text = forcing.prompt_section(TimeToolsConfig(force_judge=True, force_flush_after_evals=8), PROBLEM)
    assert "a reviewer who reads your last 3 evaluations" in text and "narrow tweaks" in text


# ----------------------------------------------------------------------------- v5: submit at the end, idle review

def test_submit_at_end_refuses_until_no_room(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.6], force_submit_at_end=True)
    st = tools.state
    run(tools.run_job(command="evaluate"))
    ok, why = forcing.submit_allowed(st, tools.config)
    assert not ok and "time is left for another full evaluation" in why
    assert "Your time is not priced" in forcing.submit_refused_text(st, tools.config)
    st.agent_s = st.budget_s - 60.0                                         # 1 min left, evaluations take 10
    assert forcing.submit_allowed(st, tools.config)[0]
    assert not forcing.prompt_section(tools.config, PROBLEM)          # no rule in the prompt (same as lambda > 0)


def test_idle_review_forces_a_flush(tmp_path, monkeypatch):
    from time_aware import judge
    calls = []

    async def fake_ask(base_url, model, messages, *a, **k):
        calls.append(messages[-1]["content"])
        return {"plateaued": True, "reason": "You have only been sleeping.", "verdicts": []}

    monkeypatch.setattr(judge, "ask", fake_ask)
    tools, _ = _tools(tmp_path, monkeypatch, [0.5], force_judge=True, force_judge_min_evals=3,
                      force_judge_idle_minutes=20, force_flush_after_evals=8)
    st = tools.state
    task, trace = _hook_task(True, forcing.config_dict(tools.config))
    trace.state = st
    run(tools.run_job(command="evaluate"))                                  # one eval, judge not yet due
    assert run(task.clock_in_tool_results(_request("slept"), trace)) is None or not calls   # not idle long enough
    import types
    call = lambda a, b: types.SimpleNamespace(time=types.SimpleNamespace(start=a, end=b), usage=None)
    trace.calls = [call(0.0, 1.0), call(2000.0, 2001.0)]                     # ~33 min of real time since the start
    st.last_full_eval_used_s = 0.0
    out = run(task.clock_in_tool_results(_request("sleep 600 done"), trace)).messages[-1].content
    assert len(calls) == 1 and "has not run an official evaluation for" in calls[0]
    assert "judged that you have been waiting rather than working: You have only been sleeping." in out
    assert st.flush_required and st.judge_log[-1]["kind"] == "idle"
    st.flush_required = False
    run(task.clock_in_tool_results(_request("more"), trace))
    assert len(calls) == 1                                                  # at most once per 20 min


def test_flush_log_marks_forced_flushes(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5])
    run(tools.flush(summary="fresh start"))
    assert tools.state.flush_log[-1][3] is False


def test_forced_forecast_before_full_eval(tmp_path, monkeypatch):
    tools, calls = _tools(tmp_path, monkeypatch, [0.5, 0.6, 0.7], forecast_ledger=True, settings_subset=True,
                          force_forecast_before_eval=True)
    st = tools.state
    out = run(tools.run_job(command="evaluate"))
    assert out.startswith("[harness] Not run: before a full evaluation, call forecast") and not calls
    assert st.n_eval_refused_no_forecast == 1 and st.jobs_s == 0
    bad = run(tools.forecast_ledger_tool(job="eval", low_minutes=5, high_minutes=15))
    assert "Forecast not recorded" in bad and "expected_score" in bad and st.pending_forecast is None
    run(tools.forecast_ledger_tool(job="eval", low_minutes=5, high_minutes=15, expected_score=0.4))  # empty ledger
    out = run(tools.run_job(command="evaluate"))
    assert "Your forecast for this job" in out and st.pending_forecast is None and len(calls) == 1
    run(tools.run_job_settings(command="evaluate", settings=["a"]))         # a subset is exempt
    assert len(calls) == 2
    bad = run(tools.forecast_ledger_tool(job="eval", low_minutes=5, high_minutes=15, expected_score=0.6))
    assert "based_on" in bad                                                # the ledger now has entries
    run(tools.forecast_ledger_tool(job="eval", low_minutes=5, high_minutes=15, expected_score=0.6, based_on=[0]))
    assert "Before every full evaluation, call `forecast` first" in forcing.prompt_section(tools.config, PROBLEM)


# ----------------------------------------------------------------------------- live forcing (forced tool calls)

LIVE = dict(forecast_ledger=True, force_forecast_live=True, force_reflect_live=True, force_flush_live=True)


def test_live_forecast_queues_the_eval_and_forces_reflection(tmp_path, monkeypatch):
    from time_aware.servers.time_tools import FORCE_TOOL
    tools, calls = _tools(tmp_path, monkeypatch, [0.5, 0.6], **LIVE)
    st = tools.state
    out = run(tools.run_job(command="evaluate"))
    assert out.startswith("Queued: this full evaluation runs right after your forecast.") and not calls
    assert out.endswith(FORCE_TOOL.format("forecast")) and forcing.TAG not in out and st.jobs_s == 0
    out = run(tools.forecast_ledger_tool(job="eval", low_minutes=5, high_minutes=15, expected_score=0.4))
    assert "Forecast recorded." in out and "Your queued full evaluation:" in out and len(calls) == 1
    assert "Your forecast for this job" in out and out.endswith(FORCE_TOOL.format("reflect"))
    assert st.queued_job is None and st.n_forced_forecasts == 1 and st.n_forced_reflections == 1
    out = run(tools.reflect(note="Took 10 min as forecast; the score rose less than I expected."))
    assert out.startswith("Noted.") and "TA_FORCE_TOOL" not in out
    assert st.ledger[-1]["kind"] == "note" and "note after job 0" in forcing.ledger_text(st)


def test_live_plateau_forces_flush_after_reflection_without_text(tmp_path, monkeypatch):
    from time_aware.servers.time_tools import FORCE_TOOL
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.5, 0.5], force_status=True, force_flush_after_evals=2, **LIVE)
    st = tools.state
    for _ in range(3):
        run(tools.forecast_ledger_tool(job="e", low_minutes=5, high_minutes=15, expected_score=0.5,
                                       based_on=[0] if st.ledger else None))
        out = run(tools.run_job(command="evaluate"))
        if "Queued" in out:
            out = run(tools.forecast_ledger_tool(job="e", low_minutes=5, high_minutes=15, expected_score=0.5,
                                                 based_on=[0] if st.ledger else None))
        r = run(tools.reflect(note="no change"))
    assert st.flush_required and "Plateau:" not in out and "Call flush" not in out
    assert r.endswith(FORCE_TOOL.format("flush"))
    flushed = run(tools.flush(summary="My last attempts all scored 0.5; I will try a different model."))
    assert flushed.startswith(FLUSH_MARKER) and not st.flush_required


def test_live_idle_review_uses_text_and_never_rewrites_tools(tmp_path, monkeypatch):
    import types

    import verifiers.v1 as vf
    from time_aware import judge

    async def fake_ask(*a, **k):
        return {"plateaued": True, "reason": "Only sleeping.", "verdicts": []}

    monkeypatch.setattr(judge, "ask", fake_ask)
    tools, _ = _tools(tmp_path, monkeypatch, [0.5], force_judge=True, force_judge_idle_minutes=20,
                      force_flush_after_evals=8, **LIVE)
    st = tools.state
    task, trace = _hook_task(True, forcing.config_dict(tools.config))
    trace.state = st
    run(tools.forecast_ledger_tool(job="e", low_minutes=5, high_minutes=15, expected_score=0.5))
    run(tools.run_job(command="evaluate"))
    call = lambda a, b: types.SimpleNamespace(time=types.SimpleNamespace(start=a, end=b), usage=None)
    trace.calls = [call(0.0, 1.0), call(2000.0, 2001.0)]
    st.last_full_eval_used_s = 0.0
    req = _request("sleep 600 done")
    req = req.model_copy(update={"tools": [vf.Tool(name=n, description=n, parameters={"type": "object"})
                                           for n in ("bash", "run_job", "flush")]})
    out = run(task.clock_in_tool_results(req, trace))
    assert st.flush_required and "waiting rather than working" in out.messages[-1].content
    assert out.tools == req.tools                     # verifiers forbids interceptors to rewrite tools


def test_forced_tool_patch_strips_marker():
    core = pytest.importorskip("verifiers.v1.harnesses.utils.core")
    if not hasattr(core, "_forced_tool"):
        pytest.skip("verifiers_forcetool.patch not applied")
    msgs = [{"role": "assistant", "content": ""},
            {"role": "tool", "content": "Queued.\n[[TA_FORCE_TOOL:forecast]]", "tool_call_id": "1"}]
    tools = [{"type": "function", "function": {"name": n}} for n in ("bash", "forecast")]
    assert core._forced_tool(msgs, tools) == {"type": "function", "function": {"name": "forecast"}}
    assert msgs[-1]["content"] == "Queued." and core._forced_tool(msgs, tools) is None


def test_flush_restores_the_best_workspace(tmp_path, monkeypatch):
    ws, bundle = tmp_path / "ws", tmp_path / "bundle"
    (ws / "pkg").mkdir(parents=True)
    (bundle / "tests" / "meta").mkdir(parents=True)
    (bundle / "tests" / "meta" / "pristine_manifest.json").write_text(json.dumps({"pkg/a.py": "h", "pkg/img.py": "h2"}))
    pristine = {"pkg/a.py": b"orig\n"}

    def snap(problem, host):
        files = {}
        for p in sorted((Path(host) / "pkg").rglob("*")):
            rel = p.relative_to(host).as_posix()
            if p.is_file() and pristine.get(rel) != p.read_bytes():
                files[rel] = base64.b64encode(p.read_bytes()).decode()
        return json.dumps({"files": files, "deleted": [], "skipped": []})

    tools, _ = _tools(tmp_path, monkeypatch, [0.6, 0.4], force_flush_restore_best=True, force_status=True,
                      force_flush_after_evals=8)
    monkeypatch.setattr(mb, "snapshot_solution", snap)
    monkeypatch.setattr(mb, "load_problem", lambda task: {**PROBLEM, "bundle": str(bundle)})
    monkeypatch.setattr(mb, "workspace_files", lambda problem: dict(pristine))
    st = tools.state
    st.host_workdir = str(ws)
    (ws / "pkg" / "a.py").write_text("v1\n")
    run(tools.run_job(command="evaluate"))                                  # the best: 0.6
    (ws / "pkg" / "a.py").write_text("v2\n")
    (ws / "pkg" / "new.py").write_text("tmp\n")
    run(tools.run_job(command="evaluate"))                                  # worse: 0.4
    out = run(tools.flush(summary="the v2 idea did not work"))
    assert (ws / "pkg" / "a.py").read_text() == "v1\n" and not (ws / "pkg" / "new.py").exists()
    assert (ws / ".taskkit" / "abandoned" / "1" / "files" / "pkg" / "a.py").read_text() == "v2\n"
    assert "restored to your best valid evaluated workspace (job 0, visible score 0.6000)" in out
    assert "its visible score was 0.4000" in out and st.n_restores == 1
    out = run(tools.flush(summary="again"))                                 # already the best: nothing to restore
    assert "restored" not in out and st.n_restores == 1


def test_use_all_time_intercepts_submit_with_the_original_prompt(tmp_path, monkeypatch):
    cfg = dict(force_submit_at_end=True)
    assert "submit" in _registered(TimeToolsConfig(**cfg))
    base = forcing.prompt_section(TimeToolsConfig(force_status=True), PROBLEM) or ""
    assert "submit" not in (forcing.prompt_section(TimeToolsConfig(force_submit_at_end=True, force_status=True), PROBLEM) or "").replace(base, "")
    tools, _ = _tools(tmp_path, monkeypatch, [0.5, 0.6], **cfg)
    st = tools.state
    run(tools.run_job(command="evaluate"))
    out = run(tools.submit(path="."))
    assert out.startswith("[harness] Submission recorded.") and st.submitted is None and st.submit_candidate == PROGRAM
    assert st.n_submit_intercepted == 1
    st.agent_s = st.budget_s - 60.0                                         # no time for another evaluation
    out = run(tools.submit(path="."))
    assert "The episode is over" in out and st.submitted == PROGRAM

def test_judge_since_restart_sees_only_the_current_approach(tmp_path, monkeypatch):
    """Judge v2 (Nov 22, user): only the judge's input changes. After a restart it sees the scores and best since the
    restart and nothing from before; long blobs are dropped from results; the instructions are otherwise v5c's."""
    from time_aware import judge
    seen = {}

    async def fake_ask(base_url, model, messages, samples, max_tokens, timeout_s):
        seen["prompt"], seen["system"] = messages[-1]["content"], messages[0]["content"]
        return {"plateaued": False, "reason": "Still improving.", "verdicts": []}

    monkeypatch.setattr(judge, "ask", fake_ask)
    tools, _ = _tools(tmp_path, monkeypatch, [0.61, 0.62, 0.3, 0.35, 0.41], force_judge=True, force_judge_min_evals=3,
                      force_judge_since_restart=True, force_flush_after_evals=8)
    st = tools.state
    task, trace = _hook_task(True, forcing.config_dict(tools.config))
    trace.state = st
    for _ in range(2):
        run(tools.run_job(command="evaluate"))
    assert st.restart_scores == [0.61, 0.62]
    run(tools.flush(summary="trying a different model class"))
    assert st.restart_scores == [] and st.judge_notes == [] and st.best_visible == pytest.approx(0.62)
    outs = [run(tools.run_job(command="evaluate")) for _ in range(3)]
    assert st.restart_scores == [0.3, 0.35, 0.41] and st.judge_pending is not None
    req = _judge_request(3)
    req.messages[-1] = req.messages[-1].model_copy(update={"content": outs[-1] + "\nlabels=" + "A" * 400})
    run(task.clock_in_tool_results(req, trace))
    p = seen["prompt"]
    assert "Scores since that restart, in order: 0.3000, 0.3500, 0.4100. Best since that restart: 0.4100." in p
    assert "0.6100" not in p and "0.6200" not in p                  # nothing from before the restart
    assert "A" * 200 not in p and "characters omitted" in p
    assert "be patient" not in p and "Decide whether the agent has plateaued" in p   # same instructions as v5c
    assert "impatient" in seen["system"] and not st.flush_required
    assert judge.clean("x " + "A" * 400 + " y") == "x <400 characters omitted> y"


def test_judge_since_restart_leaves_the_agent_prompt_unchanged():
    base = dict(force_judge=True, force_judge_min_evals=3, force_flush_after_evals=8, forecast_ledger=True)
    assert (forcing.prompt_section(TimeToolsConfig(**base), PROBLEM)
            == forcing.prompt_section(TimeToolsConfig(**base, force_judge_since_restart=True), PROBLEM))
