"""Harness Forcing v5e fixes and restart pacing (Nov 26; time_tools.py fixes_v5e, forcing.py force_flush_min_gap_frac),
offline as test_harness_forcing.py."""
import base64
import json
from pathlib import Path

from test_harness_forcing import PROBLEM, _tools, run
from time_aware import forcing
from time_aware.domains import mlsbench as mb
from time_aware.servers.time_tools import FLUSH_MARKER


def _restore_setup(tmp_path, monkeypatch, **cfg):
    ws, bundle, seed = tmp_path / "ws", tmp_path / "bundle", tmp_path / "work" / "seeds" / "stub-task"
    (ws / "pkg").mkdir(parents=True)
    (bundle / "tests" / "meta").mkdir(parents=True)
    manifest = {"pkg/a.py": "h", "pkg/img.py": "h2", "requirements.txt": "h3"}
    (bundle / "tests" / "meta" / "pristine_manifest.json").write_text(json.dumps(manifest))
    pristine = {"pkg/a.py": b"orig\n"}                                  # the scaffold; the rest is in the image only
    (seed / "pkg").mkdir(parents=True)
    (seed / "pkg" / "a.py").write_bytes(b"orig\n")
    (seed / "pkg" / "img.py").write_bytes(b"image file\n")
    (seed / "requirements.txt").write_bytes(b"torch\n")
    (seed / ".complete").write_text("")
    for rel in ("pkg/img.py", "requirements.txt"):
        (ws / rel).write_bytes((seed / rel).read_bytes())

    def snap(problem, host):
        files, deleted = {}, []
        for rel in manifest:
            p = Path(host) / rel
            if not p.is_file():
                deleted.append(rel)
            elif (pristine.get(rel) or (seed / rel).read_bytes()) != p.read_bytes():
                files[rel] = base64.b64encode(p.read_bytes()).decode()
        for p in sorted((Path(host) / "pkg").rglob("*")):
            rel = p.relative_to(host).as_posix()
            if p.is_file() and rel not in manifest:
                files[rel] = base64.b64encode(p.read_bytes()).decode()
        return json.dumps({"files": files, "deleted": deleted, "skipped": []})

    tools, _ = _tools(tmp_path, monkeypatch, [0.6, 0.4, 0.4], force_flush_restore_best=True, force_flush_after_evals=8, **cfg)
    monkeypatch.setattr(mb, "WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.setattr(mb, "snapshot_solution", snap)
    monkeypatch.setattr(mb, "load_problem", lambda task: {**PROBLEM, "bundle": str(bundle)})
    monkeypatch.setattr(mb, "workspace_files", lambda problem: dict(pristine))
    tools.state.host_workdir = str(ws)
    return tools, ws


def _break_originals_and_flush(tools, ws):
    (ws / "pkg" / "a.py").write_text("v1\n")
    run(tools.run_job(command="evaluate"))                              # the best: 0.6
    (ws / "pkg" / "a.py").write_text("v2\n")
    (ws / "pkg" / "img.py").write_text("edited image file\n")         # an original outside the scaffold, changed
    (ws / "requirements.txt").unlink()                                  # an original deleted (v5d ts-exogenous-forecast)
    run(tools.run_job(command="evaluate"))                              # worse: 0.4
    return run(tools.flush(summary="the v2 idea did not work"))


def test_v5e_restore_puts_back_changed_and_deleted_originals(tmp_path, monkeypatch):
    tools, ws = _restore_setup(tmp_path, monkeypatch, fixes_v5e=True)
    out = _break_originals_and_flush(tools, ws)
    assert (ws / "pkg" / "a.py").read_text() == "v1\n"
    assert (ws / "pkg" / "img.py").read_text() == "image file\n" and (ws / "requirements.txt").read_text() == "torch\n"
    assert "Not restored" not in out


def test_v5d_restore_unchanged(tmp_path, monkeypatch):
    tools, ws = _restore_setup(tmp_path, monkeypatch)
    out = _break_originals_and_flush(tools, ws)
    assert "Not restored: pkg/img.py" in out and not (ws / "requirements.txt").exists()


def test_v5e_duplicate_refusal_names_the_rule_break(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.9, 0.9], violations=["bad edit"], force_dedupe_evals=True, fixes_v5e=True)
    run(tools.run_job(command="evaluate"))
    out = run(tools.run_job(command="evaluate"))
    assert "Not run" in out and "broke the edit rules" in out


def test_v5e_submit_repeat_refused_without_invitation(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5], force_submit_at_end=True, fixes_v5e=True)
    st = tools.state
    run(tools.run_job(command="evaluate"))
    out = run(tools.submit(path="."))
    assert "Submission recorded" in out and "evaluated in job 0 (visible score 0.5000)" in out
    assert "call submit again" not in out and st.submitted is None
    out = run(tools.submit(path="."))
    assert "Not recorded again" in out and st.n_submit_repeats == 1 and st.n_submit_intercepted == 2


def test_v5e_rejected_evaluations_do_not_set_the_duration(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.9], charged_s=5.0, violations=["bad edit"], force_flush_after_evals=8,
                      fixes_v5e=True)
    run(tools.run_job(command="evaluate"))
    assert tools.state.full_eval_s == [] and tools.state.n_full_eval == 1


def test_restart_pacing(tmp_path, monkeypatch):
    tools, _ = _tools(tmp_path, monkeypatch, [0.5] * 6, charged_s=900.0, force_flush_after_evals=2,
                      force_flush_max=10, force_flush_min_gap_frac=0.25)   # 5 h budget: 75 min between restarts
    st = tools.state
    for _ in range(3):
        run(tools.run_job(command="evaluate"))
    assert st.used_s < 0.25 * st.budget_s and not st.flush_required    # 45 min in: too soon for the first restart
    for _ in range(3):
        run(tools.run_job(command="evaluate"))
    assert st.flush_required                                            # 90 min in: past the 75-min gap
    text = forcing.prompt_section(tools.config, PROBLEM)
    assert "not within 25% of your time of the previous restart" in text
