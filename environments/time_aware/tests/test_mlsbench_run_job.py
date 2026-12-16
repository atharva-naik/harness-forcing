"""MLS-Bench run_job with and without a forecast range, guard passing or not (offline: the
official evaluation is stubbed, so no MLS-Bench clone, apptainer or GPU is needed).

    python -m pytest tests/test_mlsbench_run_job.py -q

Regression test for the Oct 25 - Nov 18 bug: a guard-passing job without low/high_minutes ran,
was charged and registered, then crashed in forecast_grade(None, None, ...), so the agent got
"must be real number, not NoneType" instead of its score.
"""

import asyncio
import json

import pytest

from time_aware import clock as ck
from time_aware.domains import mlsbench as mb
from time_aware.servers.time_tools import TimeTools, TimeToolsConfig


def _tools(tmp_path, monkeypatch, *, violations):
    rec = {"ran": True, "charged_s": 600.0, "real_s": 600.0, "visible_score": 0.4242,
           "metrics": {"ari_blobs": 0.4242}, "violations": violations,
           "steps": {"guard": {"rc": 1 if violations else 0}, "evals": {"rc": 0}}}
    monkeypatch.setattr(mb, "task_of", lambda tid: tid)
    monkeypatch.setattr(mb, "load_problem", lambda task: {"id": task, "verifier_timeout_s": 3600})
    monkeypatch.setattr(mb, "snapshot_solution", lambda p, ws: "PROGRAM")
    monkeypatch.setattr(mb, "run_full_job", lambda p, ws, timeout_s, settings=None: dict(rec))
    tools = TimeTools(TimeToolsConfig())
    st = tools.state
    st.domain, st.task_id, st.budget_s, st.host_workdir = "mlsbench", "stub-task", 5 * 3600.0, str(tmp_path)
    st.theta = ck.TimeModel(1.0, 0.0, 0.0, 0.0, 0.01, 1.0).to_dict()
    return tools


@pytest.mark.parametrize("rng", [{}, {"low_minutes": 5, "high_minutes": 20}, {"low_minutes": 0, "high_minutes": 20},
                                 {"low_minutes": 30, "high_minutes": 5}, {"low_minutes": 5}])
@pytest.mark.parametrize("violations", [[], ["edit outside the allowed range"]])
def test_score_is_returned_with_or_without_a_range(tmp_path, monkeypatch, rng, violations):
    tools = _tools(tmp_path, monkeypatch, violations=violations)
    st = tools.state
    out = asyncio.run(tools.run_job(command="evaluate", **rng))
    assert "official score over the visible settings: 0.4242" in out
    assert "This full job took" in out and len(st.jobs) == 1 and st.jobs_s == 600.0
    reg = [json.loads(l) for l in (tmp_path / ".taskkit" / "registry.jsonl").read_text().splitlines()]
    assert len(reg) == 1 and reg[0]["valid"] == (not violations)
    assert reg[0]["accuracy"] == (0.0 if violations else pytest.approx(0.4242))
    # one forecast-credit record per run_job call, graded only for a usable range on a valid workspace
    assert len(st.forecast_credit) == 1
    graded = rng == {"low_minutes": 5, "high_minutes": 20} and not violations
    assert (st.forecast_credit[0][1] is not None) == graded == ("forecast_grade" in st.jobs[0])
    if graded:
        assert st.forecast_credit[0][1] == pytest.approx(ck.forecast_grade(5, 20, 600.0))
        assert st.jobs[0]["forecast_hit"]
