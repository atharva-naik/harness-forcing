"""Tools-offered, unforced arm (Nov 26; configs/eval_mlsbench_tools{,_q38}.toml): the same tools as Harness Forcing
(flush and reflect included), no trigger. Offline, with the official evaluation stubbed as in test_harness_forcing.py.

    python -m pytest tests/test_tools_offered.py -q
"""
import re
import tomllib
from pathlib import Path

import pytest

from test_harness_forcing import PROBLEM, _registered, _tools, run
from time_aware import forcing
from time_aware.servers.time_tools import FLUSH_MARKER, FORCE_TOOL, RESAMPLE, TimeToolsConfig

CONFIGS = Path(__file__).parents[1] / "configs"


def _tools_cfg(name: str) -> dict:
    text = re.sub(r"\$\{\w+\}", "1", (CONFIGS / name).read_text())   # launcher placeholders
    src = tomllib.loads(text)["source"][0]["env"]["taskset"]["tools"]
    src.pop("judge_base_url", None)
    return src


@pytest.mark.parametrize("name", ["eval_mlsbench_tools.toml", "eval_mlsbench_tools_q38.toml"])
def test_same_tools_as_forcing_and_no_trigger(name):
    cfg = TimeToolsConfig(**_tools_cfg(name))
    forced = TimeToolsConfig(**_tools_cfg(name.replace("tools", "forcing_v5d")))
    assert set(_registered(cfg)) == set(_registered(forced))          # identical tool set
    assert {"flush", "reflect", "forecast", "run_experiment", "run_job", "submit"} <= set(_registered(cfg))
    assert "restores the best one" in _registered(cfg)["flush"] or "best valid evaluated" in _registered(cfg)["flush"]
    assert not forcing.flush_forcing_on(cfg) and not forcing.submit_gate_on(cfg)
    assert not (cfg.force_forecast_live or cfg.force_reflect_live or cfg.force_flush_live or cfg.force_judge
                or cfg.force_forecast_resample or cfg.force_dedupe_evals or cfg.flush_tool)


def test_prompt_lists_the_tools_without_rules():
    cfg = TimeToolsConfig(**_tools_cfg("eval_mlsbench_tools.toml"))
    text = forcing.prompt_section(cfg, PROBLEM)
    for tool in ("`run_experiment(", "`forecast(", "`reflect(note)`", "settings=[...]"):
        assert tool in text
    assert "enforces" not in text and "must call" not in text and "preceded by your forecast" not in text


def test_nothing_is_forced_and_flush_restores_the_best(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.6, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4],
                      **_tools_cfg("eval_mlsbench_tools.toml"))
    st = tools.state
    outs = [run(tools.run_job(command="evaluate")) for _ in range(10)]   # no forecast, no improvement for 9 evals
    assert not any(FORCE_TOOL.split("{")[0] in o or RESAMPLE.split("{")[0] in o for o in outs)
    assert st.n_full_eval == 10 and not st.flush_required and st.n_forced_flushes == 0
    out = run(tools.reflect(note="no gain from X"))
    assert out.startswith("Noted.") and FORCE_TOOL.split("{")[0] not in out
    out = run(tools.flush(summary="tried X; next Y"))                    # the agent's own restart
    assert out.startswith(FLUSH_MARKER) and st.n_forced_flushes == 0


def test_early_submit_ends_the_episode(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5], **_tools_cfg("eval_mlsbench_tools.toml"))
    run(tools.run_job(command="evaluate"))
    out = run(tools.submit(path="."))
    assert out.startswith("Submitted your workspace") and tools.state.submitted is not None


@pytest.mark.parametrize("name", ["eval_mlsbench_forcing_v5d.toml", "eval_mlsbench_forcing_v5d_q38.toml"])
def test_config_file_is_the_derived_tools_offered_config(name):
    forced = TimeToolsConfig(**_tools_cfg(name))
    want = TimeToolsConfig(**_tools_cfg(name.replace("forcing_v5d", "tools")))
    assert forcing.tools_offered(forced).model_dump() == want.model_dump()


@pytest.mark.parametrize("name", ["eval_mlsbench_forcing_v5d.toml"])
def test_student_prompt_swap_is_exact(name):
    forced = TimeToolsConfig(**_tools_cfg(name))
    old, new = forcing.student_prompt_swap(forced)
    for problem in (PROBLEM, None):
        f = forcing.prompt_section(forced, problem)
        assert f.count(old) == 1
        assert f.replace(old, new) == forcing.prompt_section(forcing.tools_offered(forced), problem)
