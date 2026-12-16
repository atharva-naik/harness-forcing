"""flush-tool arm (Oct 30): prompt, conditional advertising, job log, and the harness rebuild."""

import json
import os
import subprocess
import sys
import types

import pytest

from time_aware import prompts
from time_aware.servers import time_tools as tt


def test_prompt_mentions_flush_only_when_enabled():
    off = prompts.time_budget(3600, 0.0)
    on = prompts.time_budget(3600, 0.0, flush_tool=True)
    assert "flush(" not in off and "Four tools manage time" in off
    assert "Five tools manage time" in on and "`flush(summary)`" in on
    assert on.index("`flush(summary)`") < on.index("`submit(path)`")


def test_flush_advertised_only_in_the_flush_arm():
    for enabled in (False, True):
        tools = tt.TimeTools.__new__(tt.TimeTools)
        tools.config = tt.TimeToolsConfig(flush_tool=enabled)
        tools._with_state = lambda fn: fn
        names = []
        tools.register(types.SimpleNamespace(add_tool=lambda fn, name, description: names.append(name)))
        assert ("flush" in names) is enabled and "run_job" in names and "submit" in names


def test_job_log_script(tmp_path):
    os.makedirs(tmp_path / ".taskkit")
    (tmp_path / ".taskkit/registry.jsonl").write_text(
        json.dumps({"job": 0, "accuracy": 0.4}) + "\n" + json.dumps({"job": 1, "accuracy": 0.7}) + "\n"
        + json.dumps({"job": 1, "accuracy": 0.6}) + "\n")
    rec = {"job": 1, "mode": "full", "command": "python3 x.py", "took_min": 3.0, "exit_code": 0}
    out = subprocess.run([sys.executable, "-c", tt.JOB_LOG, str(tmp_path), "1", json.dumps(rec)],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip().endswith("0.7")
    line = json.loads((tmp_path / "experiments.jsonl").read_text().splitlines()[-1])
    assert line["visible_accuracy"] == 0.7 and line["command"] == "python3 x.py"


def test_harness_knows_the_marker():
    core = pytest.importorskip("verifiers.v1.harnesses.utils.core")
    if not hasattr(core, "FLUSH_MARKER"):
        pytest.skip("verifiers without the flush patch")
    assert core.FLUSH_MARKER == tt.FLUSH_MARKER
