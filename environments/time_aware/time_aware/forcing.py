"""Harness Forcing: a hand-set schedule for how an agent spends its time (Nov 19).

The harness decides *when* (when to measure, when the agent has plateaued and must restart with a
fresh approach, when it may submit, when to finalize); the model decides *what* (which small
experiments to run, which settings to evaluate, how to extrapolate, which candidate to keep).
Everything the harness enforces is shown to the agent, in the prompt and in tool results, before it
is enforced. Design and switches: docs/time_aware/HARNESS_FORCING.md.

Pure functions over the rollout state (`time_aware.state.ClockState`) and a config with the
`force_*` / `experiment_tool` / `settings_subset` / `forecast_ledger` fields of TimeToolsConfig
(any object with those attributes), so they can be tested without a model or a sandbox. Only
official evaluations of all visible settings ("full") count for the plateau rule and the submit
gate: their scores are comparable across the episode. Subset evaluations and the agent's own
experiments are recorded in the ledger but measure different things.
"""

from __future__ import annotations

import base64
import json
import re
import statistics
from pathlib import Path

from time_aware import clock as ck

TAG = "[harness]"
METRIC_LINE = re.compile(r"^\s*METRIC\s+([A-Za-z0-9_.:/-]+)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$",
                         re.M)
LEDGER_ROWS = 30          # rows shown in tool results (the full ledger is in the trace)
NUDGE_EVERY_S = 15 * 60   # repeat harness reminders in shell results at most this often (used time)
NO_ESTIMATE_ROOM_S = 10 * 60  # "time for another full evaluation" before any has run


# ----------------------------------------------------------------------------- switches

FIELDS = ("experiment_tool", "settings_subset", "forecast_ledger", "force_submit_min_evals",
          "force_submit_min_frac", "force_status", "force_eval_nudge_frac", "force_flush_after_evals",
          "force_flush_min_minutes", "force_flush_max", "force_flush_grace", "force_min_improvement",
          "force_finalize", "force_dedupe_evals", "force_flush_same_outcome", "force_same_outcome_tol",
          "force_submit_after_plateaus", "force_judge", "force_judge_min_evals", "force_judge_window",
          "force_judge_turns", "force_judge_samples", "force_judge_since_restart", "force_forecast_resample", "judge_base_url", "judge_model", "judge_max_tokens",
          "judge_timeout_s", "force_submit_at_end", "force_judge_idle_minutes", "force_forecast_before_eval",
          "force_forecast_live", "force_reflect_live", "force_flush_live", "force_flush_restore_best",
          "force_hide_submit", "offer_flush", "reflect_tool", "fixes_v5e", "force_flush_min_gap_frac")


def config_dict(tools_cfg) -> dict:
    """The forcing switches of a TimeToolsConfig, for the task (its tool-result hook)."""
    return {k: getattr(tools_cfg, k) for k in FIELDS}

def submit_gate_on(cfg) -> bool:
    return (cfg.force_submit_min_evals > 0 or cfg.force_submit_min_frac > 0 or cfg.force_submit_after_plateaus > 0
            or getattr(cfg, "force_submit_at_end", False))


def flush_forcing_on(cfg) -> bool:
    return cfg.force_flush_after_evals > 0 or cfg.force_flush_same_outcome > 0 or getattr(cfg, "force_judge", False)


def _same_outcome(a: float, b: float, tol: float) -> bool:
    """Two full evaluations have the same outcome when their official visible scores differ by at
    most tol (score units). The score is what the agent itself sees, so the rule is a function of
    the agent's own context (no per-task noise estimate the agent lacks; user, Nov 20)."""
    return abs(float(a) - float(b)) <= tol + 1e-12


def any_forcing(cfg) -> bool:
    return (submit_gate_on(cfg) or flush_forcing_on(cfg) or cfg.force_status or cfg.force_finalize
            or cfg.force_eval_nudge_frac > 0 or cfg.force_dedupe_evals or getattr(cfg, "force_forecast_before_eval", False))


def any_new(cfg) -> bool:
    return (any_forcing(cfg) or cfg.experiment_tool or cfg.settings_subset or cfg.forecast_ledger
            or getattr(cfg, "offer_flush", False) or getattr(cfg, "reflect_tool", False))


# ----------------------------------------------------------------------------- timing

def full_eval_minutes(st) -> float | None:
    """Median wall time of the full official evaluations so far (minutes), or None."""
    return statistics.median(st.full_eval_s) / 60.0 if st.full_eval_s else None


def room_for_full_eval(st, factor: float = 1.2) -> bool:
    m = full_eval_minutes(st)
    need = factor * m * 60.0 if m is not None else NO_ESTIMATE_ROOM_S
    return st.left_s >= need


def fmt_minutes(m: float) -> str:
    return f"{m * 60:.0f} s" if m < 1 else f"{m:.0f} min"


def rounds_left(st) -> int | None:
    m = full_eval_minutes(st)
    return int(st.left_s // (m * 60.0)) if m else None


def used_frac(st) -> float:
    return st.used_s / max(st.budget_s, 1.0)


# ----------------------------------------------------------------------------- ledger

def parse_metrics(text: str) -> dict[str, float]:
    """`METRIC name=value` lines an experiment printed (the last value of each name wins)."""
    out = {}
    for name, val in METRIC_LINE.findall(text or ""):
        try:
            out[name] = float(val)
        except ValueError:
            continue
    return out


def add_ledger(st, **entry) -> dict:
    entry = {"id": len(st.ledger), "at_min": round(st.used_s / 60.0, 1), **entry}
    st.ledger.append(entry)
    return entry


def _fmt_row(e: dict) -> str:
    if e["kind"] == "official":
        what = "official eval" + (f" [{', '.join(e['settings'])}]" if e.get("subset") else " [all visible]")
        if not e.get("valid", True):
            res = "broke the edit rules"
        elif e.get("score") is None:
            res = "no score"
        else:
            res = f"visible score {e['score']:.4f}"
    elif e["kind"] == "note":
        return f"#{e['id']} {e['at_min']:.0f} min: note after job {e.get('after_job')}: {e.get('note', '')}"
    else:
        what = "experiment" + (f" (scale {e['scale']:g})" if e.get("scale") else "")
        res = (", ".join(f"{k}={v:g}" for k, v in e["metrics"].items()) if e.get("metrics")
               else f"exit code {e.get('rc')}")
    purpose = f" -- {e['purpose']}" if e.get("purpose") else ""
    return f"#{e['id']} at {e['at_min']:.0f} min: {what}, {e['minutes']:.1f} min, {res}{purpose}"


def ledger_text(st, rows: int = LEDGER_ROWS) -> str:
    if not st.ledger:
        return "Results ledger: empty (no experiments or evaluations yet)."
    shown = st.ledger[-rows:]
    head = f"Results ledger ({len(st.ledger)} entries" + (f", last {rows} shown" if len(st.ledger) > rows else "") + "):"
    return "\n".join([head] + [f"- {_fmt_row(e)[:400]}" for e in shown])


def time_extrapolation(st, based_on: list[int] | None = None) -> str:
    """Reference numbers for a forecast: each experiment's duration divided by its stated scale
    (the full run it implies if time is proportional to scale), and the full evaluations' times.
    Arithmetic only; the reasoning is the agent's."""
    exps = [e for e in st.ledger if e["kind"] == "experiment" and e.get("scale") and 0 < e["scale"] <= 1
            and (based_on is None or e["id"] in based_on)]
    parts = []
    if exps:
        implied = sorted(e["minutes"] / e["scale"] for e in exps)
        parts.append(f"Your experiments imply a full-scale run of {statistics.median(implied):.1f} min "
                     f"(duration / stated scale; range {implied[0]:.1f}-{implied[-1]:.1f} min over {len(implied)} "
                     f"experiment{'s' if len(implied) != 1 else ''}"
                     + (f": #{', #'.join(str(e['id']) for e in exps)}" if based_on else "") + ").")
    m = full_eval_minutes(st)
    if m is not None:
        parts.append(f"Full official evaluations so far took {m:.1f} min (median of {len(st.full_eval_s)}).")
    return " ".join(parts) or "No timed experiments with a stated scale yet, and no full evaluation."


# ----------------------------------------------------------------------------- plateau and best

def record_full_eval(st, cfg, score: float | None, valid: bool, charged_s: float, job: int,
                     metrics: dict | None = None) -> bool:
    """Update the best candidate and the plateau counter after a full official evaluation.

    The best candidate follows every higher valid score; the plateau counter resets only when the
    score beats the previous best by more than force_min_improvement (noise-level gains do not
    postpone a restart). Returns True if the best candidate changed."""
    if valid or not getattr(cfg, "fixes_v5e", False):   # v5e: a rejected evaluation (seconds) is not a duration
        st.full_eval_s.append(charged_s)
    st.n_full_eval += 1
    if valid:
        st.n_full_valid += 1
    if valid and score is not None:
        repeat = any(_same_outcome(score, o, cfg.force_same_outcome_tol) for o in st.outcomes)
        st.same_outcome_streak = st.same_outcome_streak + 1 if repeat else 0
        st.outcomes.append(float(score))
    if valid and score is not None and score > st.best_visible:
        first, old = st.best_visible < 0, st.best_visible
        st.best_visible, st.best_job = float(score), job
        if first or score > old + cfg.force_min_improvement:
            st.best_at_used_s, st.jobs_since_improvement = st.used_s, 0
        else:
            st.jobs_since_improvement += 1
        return True
    st.jobs_since_improvement += 1
    return False


def plateau_condition(st, cfg) -> str | None:
    """The plateau rules alone (no limit on restarts, no check of the time left)."""
    if not flush_forcing_on(cfg) or st.best_visible < 0:
        return None
    if getattr(cfg, "force_judge", False) and st.judge_why:
        if st.judge_why.startswith("you have been waiting"):
            return f"a reviewer of your work since your last evaluation judged that {st.judge_why}"
        return f"a reviewer of your last {cfg.force_judge_window} evaluations judged that you have plateaued: {st.judge_why}"
    k = cfg.force_flush_same_outcome
    if k > 0 and st.same_outcome_streak >= k:
        return f"your last {st.same_outcome_streak} full evaluations each matched the score of an earlier one (within {cfg.force_same_outcome_tol:g})"
    n = cfg.force_flush_after_evals
    if (n > 0 and st.jobs_since_improvement >= n
            and (st.used_s - st.best_at_used_s) / 60.0 >= cfg.force_flush_min_minutes):
        return f"{st.jobs_since_improvement} full evaluations without improving on your best ({st.best_visible:.4f})"
    return None


def plateau_reason(st, cfg) -> str | None:
    """Why the agent has plateaued, or None. Rule 1 (repeated outcomes): the last
    force_flush_same_outcome full evaluations each scored within force_same_outcome_tol of an earlier one.
    Rule 2 (no improvement): force_flush_after_evals full evaluations without beating the best by
    more than the margin, and force_flush_min_minutes since it last improved."""
    if not flush_forcing_on(cfg) or st.best_visible < 0 or st.flush_required:
        return None
    if st.n_forced_flushes >= cfg.force_flush_max or not room_for_full_eval(st, factor=2.0):
        return None  # a fresh approach needs time for at least one round
    gap = getattr(cfg, "force_flush_min_gap_frac", 0.0)
    if gap > 0 and st.used_s - (st.flush_log[-1][1] if st.flush_log else 0.0) < gap * st.budget_s:
        return None  # v5e pacing: restarts spread over the budget (v5d used all 10 in the first 34-103 min of 5 h)
    return plateau_condition(st, cfg)


def plateaued(st, cfg) -> bool:
    return plateau_reason(st, cfg) is not None


def write_files(root: Path, program: str) -> None:
    """A workspace snapshot (mlsbench.snapshot_solution) as plain files under `root` (replacing what is there)."""
    root = Path(root)
    if root.exists():
        for p in sorted(root.rglob("*"), reverse=True):
            p.unlink() if p.is_file() or p.is_symlink() else p.rmdir()
    root.mkdir(parents=True, exist_ok=True)
    for rel, b64 in json.loads(program).get("files", {}).items():
        p = (root / rel).resolve()
        if root.resolve() in p.parents:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(base64.b64decode(b64))


def write_best(host_workdir: str, program: str, info: dict) -> None:
    """The best valid evaluated workspace, as plain files the agent can diff or copy back:
    .taskkit/best/files/<path> plus .taskkit/best/info.json (job, score, deleted files).
    .taskkit is outside the guarded package directories and is never part of a solution."""
    if not host_workdir:
        return
    root = Path(host_workdir) / ".taskkit" / "best"
    files = root / "files"
    if root.exists():
        for p in sorted(root.rglob("*"), reverse=True):
            p.unlink() if p.is_file() or p.is_symlink() else p.rmdir()
    files.mkdir(parents=True, exist_ok=True)
    sol = json.loads(program)
    for rel, b64 in sol.get("files", {}).items():
        p = (files / rel).resolve()
        if files.resolve() not in p.parents:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(base64.b64decode(b64))
    (root / "info.json").write_text(json.dumps({**info, "deleted": sol.get("deleted", [])}, indent=1))


# ----------------------------------------------------------------------------- text the agent sees

def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def apply_plateau(st, cfg) -> str | None:
    """If a plateau rule now holds (and a restart is allowed), require a flush; returns the text for the agent."""
    why = plateau_reason(st, cfg)
    if not why:
        return None
    st.flush_required, st.flush_refusals, st.plateau_why = True, 0, why
    return flush_required_text(st, cfg)


def status_text(st, cfg) -> str:
    """After an official evaluation: where the agent stands on every rule that applies."""
    lines = []
    if st.best_visible >= 0:
        ago = (st.used_s - st.best_at_used_s) / 60.0
        lines.append(f"Best valid visible score: {st.best_visible:.4f} (job {st.best_job}, {ago:.0f} min ago; "
                     "files in .taskkit/best/).")
    else:
        lines.append("No valid full evaluation yet.")
    if flush_forcing_on(cfg) and st.best_visible >= 0:
        left = cfg.force_flush_max - st.n_forced_flushes
        parts = []
        if getattr(cfg, "force_judge", False):
            if st.full_since_flush < cfg.force_judge_min_evals:
                parts.append(f"reviewer: starts at your {_ordinal(cfg.force_judge_min_evals)} full evaluation since "
                             f"your last restart ({st.full_since_flush} so far)")
            elif st.judge_pending is not None:
                parts.append("reviewer: reviewing this evaluation (you will be told if it judges you have plateaued)")
            elif st.judge_log:
                parts.append(f"reviewer's last verdict: {'plateaued' if st.judge_log[-1].get('plateaued') else 'progressing'}")
        if cfg.force_flush_same_outcome > 0:
            parts.append(f"evaluations in a row matching an earlier score: {st.same_outcome_streak} of "
                         f"{cfg.force_flush_same_outcome}")
        if cfg.force_flush_after_evals > 0:
            parts.append(f"since the last improvement: {st.jobs_since_improvement} of {cfg.force_flush_after_evals}"
                         + (f" (and {cfg.force_flush_min_minutes:g} min)" if cfg.force_flush_min_minutes else ""))
        lines.append("Plateau check: " + "; ".join(parts) + ". "
                     + (f"A plateau means you are repeating one idea: the harness then clears your "
                        f"conversation for a substantively different approach ({left} such restart"
                        f"{'s' if left != 1 else ''} left)." if left > 0 else "No forced restarts left."))
    m, r = full_eval_minutes(st), rounds_left(st)
    if m is not None:
        lines.append(f"Full evaluations take about {fmt_minutes(m)}; about {r} more fit in the {ck.fmt_duration(st.left_s)} left.")
    if submit_gate_on(cfg):
        ok, why = submit_allowed(st, cfg)
        lines.append("Submit: accepted now." if ok else f"Submit: not yet accepted ({why}).")
    return "\n".join(f"{TAG} {l}" for l in lines)


def flush_required_text(st, cfg) -> str:
    why = st.plateau_why or "you have plateaued"
    return (f"{TAG} Plateau: {why} (best {st.best_visible:.4f}, job {st.best_job}). Call flush(summary) now: write what you tried, what "
            "worked and what failed, and what substantively different approach to try next. Your workspace, the "
            "results ledger and .taskkit/best/ are kept. Other time tools are refused until you flush; after "
            f"{cfg.force_flush_grace} refused calls the harness flushes for you with the ledger as the summary.")


def submit_allowed(st, cfg) -> tuple[bool, str]:
    if not submit_gate_on(cfg):
        return True, ""
    need = []
    if st.n_full_valid < cfg.force_submit_min_evals:
        need.append(f"{st.n_full_valid} of {cfg.force_submit_min_evals} valid full evaluations")
    if used_frac(st) < cfg.force_submit_min_frac:
        need.append(f"{used_frac(st):.0%} of the required {cfg.force_submit_min_frac:.0%} of your time used")
    if getattr(cfg, "force_submit_at_end", False):
        need.append("time is left for another full evaluation")
    p = cfg.force_submit_after_plateaus
    if p > 0 and (st.n_forced_flushes < p or plateau_condition(st, cfg) is None):
        need.append(f"{st.n_forced_flushes} of {p} forced restarts used" if st.n_forced_flushes < p
                    else "your current approach has not plateaued yet")
    if not need:
        return True, ""
    if not room_for_full_eval(st):
        return True, "no time is left for another full evaluation"
    return False, "; ".join(need)


def submit_refused_text(st, cfg) -> str:
    _, why = submit_allowed(st, cfg)
    if getattr(cfg, "force_submit_at_end", False):
        return (f"{TAG} Submit refused: {why}. Your time is not priced, so the schedule uses all of it: a submission "
                "is accepted once there is no time left for another full evaluation, and your best valid evaluated "
                "workspace is submitted automatically at the deadline. Keep improving your solution and measure it "
                "with run_job.")
    return (f"{TAG} Submit refused: {why}. The schedule accepts a submission after "
            + " and ".join(x for x in (f"{cfg.force_submit_min_evals} valid full evaluations" if cfg.force_submit_min_evals else "",
                                       f"{cfg.force_submit_min_frac:.0%} of your time" if cfg.force_submit_min_frac else "",
                                       f"{cfg.force_submit_after_plateaus} forced restarts and a further plateau"
                                       if cfg.force_submit_after_plateaus else "") if x)
            + ", or once there is no time for another full evaluation. Waiting does not open it: keep improving "
            "your solution and measure it with run_job.")


def flush_card(st, cfg, summary: str, forced_by_harness: bool) -> str:
    """What the agent sees after a flush on MLS-Bench: its summary (or the harness's), the ledger,
    the best candidate, and the time left."""
    head = (f"Your conversation was cleared for a fresh approach (restart {len(st.flush_log)}"
            + ("; the harness flushed for you after you did not call flush" if forced_by_harness else "")
            + "). Your workspace is unchanged.")
    best = (f"Best valid visible score so far: {st.best_visible:.4f} (job {st.best_job}); its files are in "
            ".taskkit/best/files/ (info in .taskkit/best/info.json). Try a substantively different approach; "
            "if it does not beat the best, restore those files before you submit."
            if st.best_visible >= 0 else "No valid full evaluation yet.")
    m, r = full_eval_minutes(st), rounds_left(st)
    timing = (f"Full evaluations take about {fmt_minutes(m)}; about {r} more fit in the time left." if m else "")
    who = "The harness's summary (from the ledger)" if forced_by_harness else "Your summary before clearing the conversation"
    return "\n\n".join(x for x in (head, best, timing, ledger_text(st), f"{who}:\n{str(summary)[:4000]}") if x)


def harness_lines(st, cfg) -> list[str]:
    """Reminders appended to other tool results (shell, file edits), throttled: a pending flush, no
    full evaluation yet, or time to finalize."""
    lines = []
    if st.flush_required and not getattr(cfg, "force_flush_live", False):
        lines.append(f"{TAG} Call flush(summary) now (plateau); other time tools are refused until you do.")
    due = st.used_s - st.last_nudge_used_s >= NUDGE_EVERY_S
    if (cfg.force_eval_nudge_frac > 0 and st.n_full_eval == 0 and used_frac(st) >= cfg.force_eval_nudge_frac
            and due):
        lines.append(f"{TAG} You have used {used_frac(st):.0%} of your time without a full official evaluation. "
                     "Measure your current workspace with run_job; your final score is the official score.")
    if (cfg.force_finalize and st.best_visible >= 0 and st.n_full_eval > 0 and not room_for_full_eval(st, 1.5)
            and due):
        lines.append(f"{TAG} Finalize: there is no time for another full evaluation. Your best valid evaluated "
                     f"workspace is job {st.best_job} (visible score {st.best_visible:.4f}), in .taskkit/best/files/. "
                     "If your current workspace is worse or was changed since its last evaluation, restore those "
                     "files, check you edited only the allowed ranges, and submit.")
    if lines and any(not l.startswith(f"{TAG} Call flush") for l in lines):
        st.last_nudge_used_s = st.used_s
    return lines


CONTINUE_MARKER = "[[TA_CONTINUE]]"  # infra/time_aware/verifiers_continue.patch


def continue_text(st, cfg) -> str:
    """Replaces the harness's continue message after a text-only reply (verifiers_continue.patch):
    why the episode goes on. Without a submit gate (or once it accepts), it asks for a submit."""
    if cfg is not None and (getattr(cfg, "force_hide_submit", False) or getattr(cfg, "force_submit_at_end", False)):
        return (f"{TAG} You ended your turn without a tool call, but the session continues until your time is up "
                "(your best valid evaluated workspace is then submitted automatically). Keep improving your solution "
                "with your tools: change it, then evaluate it with run_job.")
    ok, why = submit_allowed(st, cfg) if cfg is not None else (True, "")
    if not ok:
        return (f"{TAG} You ended your turn without a tool call, but the episode continues: submit is not yet "
                f"accepted ({why}). Keep improving your solution with your tools: change it, then evaluate it "
                "with run_job.")
    return (f"{TAG} You ended your turn without a tool call. If your solution is final, call submit now; "
            "otherwise keep improving it.")


# The tools-offered, unforced counterpart of a Harness Forcing config (Nov 26): the same tools, every trigger off.
# configs/eval_mlsbench_tools{,_q38}.toml are this applied to the v5d configs (tests/test_tools_offered.py).
TOOLS_OFFERED = dict(
    force_forecast_live=False, force_reflect_live=False, force_flush_live=False, force_submit_at_end=False,
    force_judge=False, force_judge_idle_minutes=0, force_judge_since_restart=False, force_forecast_resample=False,
    force_flush_after_evals=0, force_flush_same_outcome=0, force_flush_max=0, force_dedupe_evals=False,
    force_submit_min_evals=0, force_submit_min_frac=0.0, force_submit_after_plateaus=0, force_status=False,
    force_finalize=False, force_eval_nudge_frac=0.0, force_forecast_before_eval=False, force_hide_submit=False,
    flush_tool=False, offer_flush=True, reflect_tool=True)


def tools_offered(cfg):
    return cfg.model_copy(update={k: v for k, v in TOOLS_OFFERED.items() if k in type(cfg).model_fields})


RULES_HEADER = "\n\nThe harness enforces this schedule, and reports your standing in tool results:\n"


def student_prompt_swap(forced_cfg) -> tuple[str, str]:
    """(old, new): replacing old by new in a forced rollout's task prompt gives the tools-offered prompt (the SFT
    student's), exactly. The rules block depends on the config only, not the problem; the tools list stays and
    gains the reflect line."""
    forced = prompt_section(forced_cfg, None) or ""
    i = forced.find(RULES_HEADER)
    if i < 0:
        raise ValueError("this config's prompt has no rules block")
    student = prompt_section(tools_offered(forced_cfg), None) or ""
    j = student.find("\n- `reflect(note)`")
    if j < 0 or student[:j] != forced[:i]:
        raise ValueError("tools lists differ between the forced and tools-offered prompts")
    return forced[i:], student[j:]


def prompt_section(cfg, problem: dict | None = None) -> str | None:
    """The 'Working Schedule' section: every new tool and every rule the harness enforces."""
    if not any_new(cfg):
        return None
    out = []
    if cfg.experiment_tool:
        out.append("- `run_experiment(command, purpose, scale, timeout_minutes)` runs `command` (bash) in your "
                   "workspace as a timed experiment and records it in your results ledger. Use it for small-scale "
                   "runs you design yourself (fewer steps or epochs, less data, one dataset) to compare ideas "
                   "cheaply before a full evaluation. `scale` is your estimate of the experiment's cost as a "
                   "fraction of a full run (e.g. 0.1). Print lines `METRIC name=value` to record results. "
                   "Its time is charged like any job.")
    if cfg.settings_subset and problem:
        out.append("- `run_job(command=\"evaluate\", mode=\"full\", settings=[...])` evaluates only the visible "
                   f"settings you list (of {', '.join(f'`{s}`' for s in problem.get('visible', []))}): the "
                   "official evaluation and score over those settings only, for less time. Omit `settings` for "
                   "all visible settings.")
    if cfg.forecast_ledger:
        out.append("- `forecast(job, low_minutes, high_minutes, expected_score, based_on)` before a full "
                   "evaluation: predict its duration (an 80% range) and its visible score, and list the ledger "
                   "entries (`based_on`, e.g. [3, 5]) you extrapolate from. It returns your ledger and the "
                   "durations it implies; after the evaluation, run_job reports how your forecast compared.")
    if getattr(cfg, "reflect_tool", False) and not getattr(cfg, "force_reflect_live", False):
        out.append("- `reflect(note)` after an official evaluation: in a few sentences, what its outcome tells you (how "
                   "it compared with your forecast and why, and what to try next). The note is kept in your results "
                   "ledger.")
    rules = []
    # use-all-time mode (force_submit_at_end) adds no rule: the prompt stays the same as at lambda > 0 (user, Nov 21)
    if submit_gate_on(cfg) and not getattr(cfg, "force_submit_at_end", False):
        need = " and ".join(x for x in (
            f"at least {cfg.force_submit_min_evals} valid full evaluations" if cfg.force_submit_min_evals else "",
            f"at least {cfg.force_submit_min_frac:.0%} of your time used" if cfg.force_submit_min_frac else "",
            f"{cfg.force_submit_after_plateaus} forced restarts followed by another plateau (you have tried several "
            "distinct approaches)" if cfg.force_submit_after_plateaus else "") if x)
        rules.append(f"- `submit` is accepted after {need}, or once there is no time left for another full "
                     "evaluation.")
    if flush_forcing_on(cfg):
        conds = []
        if getattr(cfg, "force_judge", False) and getattr(cfg, "force_judge_idle_minutes", 0) > 0:
            conds.append(f"a reviewer who reads what you did since your last official evaluation judges that you have "
                         f"been waiting or idling rather than working (reviewed when you have not run a full "
                         f"evaluation for {cfg.force_judge_idle_minutes:g} min)")
        if getattr(cfg, "force_judge", False):
            conds.append(f"after a full evaluation (from your {_ordinal(cfg.force_judge_min_evals)} since your last "
                         f"restart) a reviewer who reads your last {cfg.force_judge_window} evaluations, the turns "
                         "before them and the code changes they tested judges that you are making narrow tweaks to "
                         "one idea that have stopped paying off")
        if cfg.force_flush_same_outcome > 0:
            conds.append(f"{cfg.force_flush_same_outcome} full evaluations in a row each score within "
                         f"{cfg.force_same_outcome_tol:g} of an earlier evaluation's visible score (you are cycling "
                         "through variants of one idea)")
        if cfg.force_flush_after_evals > 0:
            conds.append(f"{cfg.force_flush_after_evals} full evaluations in a row do not improve your best valid "
                         "visible score" + (f" and at least {cfg.force_flush_min_minutes:g} min have passed since it "
                         "last improved" if cfg.force_flush_min_minutes else ""))
        rules.append("- If " + ", or ".join(conds) + ", you must call `flush(summary)` to restart with a "
                     f"substantively different approach (at most {cfg.force_flush_max} times"
                     + (f", and not within {getattr(cfg, 'force_flush_min_gap_frac', 0.0):.0%} of your time of the "
                        "previous restart" if getattr(cfg, "force_flush_min_gap_frac", 0.0) > 0 else "")
                     + "). Your workspace, the "
                     "ledger and your best workspace (.taskkit/best/) are kept.")
    if getattr(cfg, "force_forecast_live", False) or getattr(cfg, "force_reflect_live", False):
        rules.append("- Each full evaluation is preceded by your forecast of it and followed by a short reflection "
                     "(`reflect`) on what its outcome tells you.")
    if getattr(cfg, "force_forecast_before_eval", False):
        rules.append("- Before every full evaluation, call `forecast` first: an 80% range for its duration, the visible "
                     "score you expect, and (once your ledger has entries) the entries you extrapolate from. Without "
                     "one, run_job does not run the full evaluation. After it, run_job tells you how your forecast "
                     "compared.")
    if cfg.force_dedupe_evals:
        rules.append("- An official evaluation of a workspace identical to one you already evaluated (with the same "
                     "settings) is not run: change your solution before evaluating it again.")
    if cfg.force_status:
        rules.append("- After each evaluation, run_job reports your best valid score so far, how many evaluations "
                     "have passed without improvement, and how many more full evaluations fit in the time left. "
                     "The best valid evaluated workspace is always saved in .taskkit/best/files/.")
    if cfg.force_eval_nudge_frac > 0:
        rules.append(f"- If you have not run a full evaluation by {cfg.force_eval_nudge_frac:.0%} of your time, the "
                     "harness reminds you.")
    if cfg.force_finalize:
        rules.append("- When there is no time for another full evaluation, the harness tells you to finalize: "
                     "restore your best valid workspace if needed, then submit.")
    text = ""
    if out:
        text += "Tools for planning your experiments:\n" + "\n".join(out)
    if rules:
        text += ("\n\n" if text else "") + "The harness enforces this schedule, and reports your standing in tool results:\n" + "\n".join(rules)
    return text
