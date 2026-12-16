"""Offline checks for the MLS-Bench domain draft: task loading and prompt rendering.

    python -m pytest tests/test_mlsbench.py -q   (needs the MLS-Bench clone; no apptainer, no GPU)

Set TIME_AWARE_MLSBENCH_DIR to the clone's harbor/tasks-docker if it is not at the default.
"""

import os
from pathlib import Path

import pytest

from time_aware import prompts
from time_aware.domains import mlsbench as mb

pytestmark = pytest.mark.skipif(not os.path.isdir(mb.BUNDLES_DIR), reason="MLS-Bench clone not found")

TASK = "ml-clustering-algorithm"


def test_lite_list_matches_the_harbor_config():
    yaml = Path(mb.BUNDLES_DIR).parent / "run-modal-lite.yaml"
    if not yaml.exists():
        pytest.skip("run-modal-lite.yaml not found")
    names = {l.strip().removeprefix("- mls-bench__") for l in yaml.read_text().splitlines()
             if l.strip().startswith("- mls-bench__")}
    assert names == set(mb.LITE) and len(mb.LITE) == 30


def test_load_lite_at_most_one_gpu():
    every = mb.load(max_gpus=1, include_unsupported=True)
    assert len(every) == 14
    runnable = mb.load(max_gpus=1)
    # the ts-* bundles build their image with RUN steps (data download, withheld test rows)
    assert {p["task"] for p in every} - {p["task"] for p in runnable} == {"ts-exogenous-forecast", "ts-imputation"}
    assert all(p["gpus"] <= 1 and p["domain"] == "mlsbench" for p in every)


def test_problem_fields():
    p = mb.load_problem(TASK)
    assert p["id"] == f"mlsbench-{TASK}" and mb.task_of(p["id"] + "@lam0.2") == TASK
    assert p["visible"] == ["blobs", "moons"] and p["hidden"] == ["digits"]
    assert p["gpus"] == 0 and p["cpus"] == 8 and p["agent_timeout_s"] == 18000
    # a directory image (Chalk) when one exists, else the SIF (babel)
    assert p["image"].removesuffix(".sif").endswith("mlsbench-harbor-scikit-learn")
    assert p["image_env"]["OMP_NUM_THREADS"] == "8"
    assert p["editable"] == [{"file": "scikit-learn/custom_clustering.py", "edit": [{"start": 36, "end": 109}]}]


def test_workspace_files_are_the_scaffold_only():
    p = mb.load_problem(TASK)
    files = mb.workspace_files(p)
    assert list(files) == ["scikit-learn/custom_clustering.py"]
    assert b"class CustomClustering" in files["scikit-learn/custom_clustering.py"]
    for name in files:
        assert not any(s in name for s in ("leaderboard", "score_spec", "parser", "dgp", "tests/", "solution/"))


def test_prompt_keeps_the_instruction_sections():
    p = mb.load_problem(TASK)
    header, title, secs = mb.sections(p, prompts.WORKDIR)
    _, _, original = mb.parse_instruction(p["instruction"])
    names = [n for n, _ in secs]
    assert header == f"MLS-Bench: {TASK}" and title == "Clustering Algorithm Design"
    # every original section but Time Budget, in order and verbatim
    kept = [(n, b) for n, b in original if n != "Time Budget"]
    assert [s for s in secs if s[0] != "Evaluating Candidates"] == kept
    assert names.index("Evaluating Candidates") == names.index("Tips") - 1
    prompt = prompts.render(header, title, secs, budget_s=5 * 3600, lam=0.2)
    assert prompt.startswith(f"# MLS-Bench: {TASK}\n\n# Clustering Algorithm Design\n")
    assert prompt.count("## Time Budget") == 1 and "Good luck." not in prompt
    assert "**5h 00m**" in prompt and "λ" not in prompt.split("## Time Budget")[0]
    assert "editable lines **36–109**" in prompt and "### `kmeans` baseline" in prompt
    assert "`blobs`" in prompt and "`digits`" not in prompt  # hidden setting names stay hidden


def test_instruction_parser_ignores_headings_in_code():
    text = "# MLS-Bench: x\n\n# T\n\n## A\n```python\n## not a section\n```\n## B\nb\n"
    assert mb.parse_instruction(text) == ("MLS-Bench: x", "T", [("A", "```python\n## not a section\n```"), ("B", "b")])


def test_debug_mode_is_not_implemented():
    rec = mb.run_full_job(mb.load_problem(TASK), "/nonexistent", mode="debug")
    assert rec["ran"] is False and rec["charged_s"] == 0.0 and "no debug mode" in rec["message"]


@pytest.mark.skipif(not os.environ.get("MLSBENCH_E2E"), reason="set MLSBENCH_E2E=1 (needs apptainer and the image; CPU only, ~1 min)")
def test_tools_end_to_end_cpu_only(tmp_path):
    """run_job -> official visible evaluation, submit -> workspace snapshot, S -> official
    verifier. Uses the toolset's inert state (no rollout), on the pristine scaffold."""
    import asyncio
    import json
    from time_aware import clock as ck
    from time_aware.servers.time_tools import TimeTools, TimeToolsConfig

    p = mb.load_problem(TASK)
    if not os.path.exists(p["image"]):
        pytest.skip("image not downloaded")
    ws = tmp_path / "workspace"
    mb.seed_workspace(p, ws)
    tools = TimeTools(TimeToolsConfig())
    st = tools.state
    st.domain, st.task_id, st.budget_s, st.host_workdir = "mlsbench", p["id"], 5 * 3600.0, str(ws)
    st.theta = ck.TimeModel(1.0, 0.0, 0.0, 0.0, 0.01, 1.0).to_dict()

    async def go():
        dbg = await tools.run_job(command="evaluate", mode="debug")
        full = await tools.run_job(command="evaluate", mode="full", low_minutes=0.1, high_minutes=2)
        sub = await tools.submit(path="scikit-learn/custom_clustering.py")
        return dbg, full, sub
    dbg, full, sub = asyncio.run(go())
    assert "no debug mode" in dbg and len(st.jobs) == 1
    assert "official score over the visible settings" in full and "ari_blobs" in full
    assert st.jobs[0]["charged_s"] == pytest.approx(st.jobs[0]["real_s"]) and st.jobs_s == st.jobs[0]["charged_s"]
    reg = [json.loads(l) for l in (ws / ".taskkit" / "registry.jsonl").read_text().splitlines()]
    assert len(reg) == 1 and reg[0]["mode"] == "full" and reg[0]["accuracy"] > 0
    assert sub.startswith("Submitted your workspace")
    s = mb.heldout_score(p, st.submitted)
    assert 0.25 < s < 0.35  # pristine scaffold (k-means fallback): 0.3029 on 2026-10-25


@pytest.mark.skipif(not os.environ.get("MLSBENCH_E2E"), reason="set MLSBENCH_E2E=1 (needs apptainer and the image; CPU only, ~3 min)")
def test_guard_fallback_cpu_only(tmp_path):
    """The final workspace is scored; when the official guard rejects it, the reward falls back
    to the last evaluated workspace the guard accepted (the user's decisions, Oct 31, Nov 1)."""
    import asyncio
    from types import SimpleNamespace
    from time_aware.state import ClockState
    from time_aware.taskset import TimeAwareTask
    p = mb.load_problem(TASK)
    if not os.path.exists(p["image"]):
        pytest.skip("image not downloaded")
    ws = tmp_path / "workspace"
    mb.seed_workspace(p, ws)
    valid_snapshot = mb.snapshot_solution(p, str(ws))       # the untouched scaffold: valid
    f = ws / p["editable"][0]["file"]
    f.write_text(f.read_text() + "\n# an edit after the editable range\n")
    bad_snapshot = mb.snapshot_solution(p, str(ws))
    bad = mb.heldout_result(p, bad_snapshot)
    assert bad == {"score": 0.0, "violation": True}
    good = mb.heldout_result(p, valid_snapshot)
    assert not good["violation"] and good["score"] > 0.2

    fake = SimpleNamespace(data=SimpleNamespace(problem=p))
    # the last valid entry (job 1) is used even though job 0 has a higher visible score
    entries = [{"mode": "full", "valid": True, "accuracy": 0.9, "program": bad_snapshot, "job": 0},
               {"mode": "full", "valid": True, "accuracy": 0.3, "program": valid_snapshot, "job": 1},
               {"mode": "full", "valid": False, "accuracy": 0.0, "program": bad_snapshot, "job": 2}]
    st = ClockState(submitted=bad_snapshot)
    asyncio.run(TimeAwareTask._mlsbench_score(fake, st, entries, bad_snapshot))
    assert st.official_score == 0.0 and st.submission_violated and st.fallback_used
    assert st.final_score == pytest.approx(good["score"])
    st = ClockState(submitted=valid_snapshot)                 # a valid submission keeps its own score
    asyncio.run(TimeAwareTask._mlsbench_score(fake, st, entries, valid_snapshot))
    assert not st.fallback_used and st.final_score == pytest.approx(good["score"]) == st.official_score
    st = ClockState(submitted=bad_snapshot)                   # no valid evaluated workspace: 0
    asyncio.run(TimeAwareTask._mlsbench_score(fake, st, entries[2:], bad_snapshot))
    assert st.fallback_used and st.final_score == 0.0
