"""The time tools: run_job, clock, forecast, submit.

A shared tool server on the host. Each call carries the calling rollout's state (the
clock, the hidden time model, and which runtime the rollout lives in). Jobs execute
inside the rollout's own runtime -- `apptainer exec instance://...` for the Apptainer
runtime, a local subprocess in the workdir for the subprocess runtime -- through a
small runner passed inline (never written to the workspace, so the agent cannot alter
how its jobs are measured). The runner reports the CPU time of the job's process tree,
which is what gets charged.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import verifiers.v1 as vf

from time_aware import clock as ck
from time_aware import faketime
from time_aware import forcing
from time_aware import snapshot as snap
from time_aware.state import ClockState

RUNNER = r"""
# TA_JOB_RUNNER_v1  (the task kit checks for this marker in an ancestor's command line)
import json, os, resource, signal, subprocess, sys, tempfile, time
cmd, timeout = sys.argv[1], float(sys.argv[2])
MAX_OUT, MAX_MEM = 64 * 2**20, 32 * 2**30  # per job: output file size, address space (Oct 26: a
# rollout's unbounded output exhausted a shared node's memory; see verifiers_bash_limits.patch)
# TA_JOB_MAX_MEMORY_BYTES overrides the address-space cap: Chalk runs 192 rollouts in 384 GB, where
# a few 20+ GB agent jobs filled a sandbox (Oct 27), so site.env.chalk sets 4 GB.
MAX_MEM = int(os.environ.get("TA_JOB_MAX_MEMORY_BYTES", MAX_MEM))
def limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUT, MAX_OUT))
    resource.setrlimit(resource.RLIMIT_AS, (MAX_MEM, MAX_MEM))
def tail(f, n):
    f.seek(0, 2); size = f.tell(); f.seek(max(0, size - n))
    return f.read().decode(errors="replace")
t0 = time.time(); timed_out = False
fo, fe = tempfile.TemporaryFile(), tempfile.TemporaryFile()
p = subprocess.Popen(["bash", "-c", cmd], stdout=fo, stderr=fe, start_new_session=True,
                     preexec_fn=limits)
try:
    p.wait(timeout=timeout)
except subprocess.TimeoutExpired:
    timed_out = True
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()
out, err = tail(fo, 6000), tail(fe, 3000)
if p.returncode == -signal.SIGXFSZ:
    err += f"\n[output exceeded {MAX_OUT // 2**20} MB; the job was stopped]"
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print("\n__TA_RESULT__" + json.dumps({"rc": p.returncode, "stdout": out[-6000:],
      "stderr": err[-3000:], "timed_out": timed_out, "cpu": ru.ru_utime + ru.ru_stime,
      "real": time.time() - t0}))
"""

MAX_SOLUTION_BYTES = 64_000
_FILE_REF = re.compile(r"[\w./-]+\.(?:py|pl|json|txt|csv|sh)\b")


class TimeToolsConfig(vf.SharedToolsetConfig):
    full_timeout_s: float = 120.0
    """Real-time limit for a full job (proxy jobs should take seconds)."""
    debug_timeout_s: float = 30.0
    max_output_chars: int = 3000
    require_forecast: bool = False
    """Ablation T3: run_job refuses to run without a valid duration forecast
    (low_minutes <= high_minutes, both > 0). Forecasts given to run_job are graded either way."""
    forecast_exp: bool = False
    """time-forecast arm (Oct 30): run_job takes low_exp/high_exp (integers 0-8, the job's
    10% and 90% duration quantiles as powers of two in minutes) instead of low/high_minutes, and
    refuses to run without them. The digits are trained with an expected pinball loss in the
    trainer (prime_rl_aux_time.patch, aux_time_mode = "digit_pinball"); run_job reports the
    job's noise-free duration after each forecast."""
    flush_tool: bool = False
    """flush-tool arm (Oct 30): advertise flush(summary), which clears the conversation (the
    harness restarts from the task statement plus the summary; the sandbox is untouched), keep
    a job log in the workspace (experiments.jsonl), and add a stall line to run_job results once
    no job has improved the best candidate for `stall_after_jobs` jobs."""
    stall_after_jobs: int = 8
    offer_flush: bool = False
    """Tools-offered arm (Nov 26): advertise flush(summary) with no rule that forces it, no stall line and no job log
    (flush_tool adds those). flush behaves as in Harness Forcing (with force_flush_restore_best it restores the best
    valid evaluated workspace first); only when to call it is left to the agent."""
    reflect_tool: bool = False
    """Tools-offered arm (Nov 26): advertise reflect(note) without forcing it after each full evaluation."""
    fixes_v5e: bool = False
    """Harness Forcing v5e fixes (Nov 26; v5d failure analysis), off by default so earlier configs keep their behaviour:
    restoring the best workspace also puts back original files the attempt changed or deleted outside the editable
    regions (from the task's seed workspace); a refused duplicate evaluation says when the matching evaluation broke
    the edit rules; an intercepted submit says whether the workspace was evaluated, and a repeat of the recorded
    submission is refused without inviting another; failed (rejected) evaluations are left out of the evaluation-time
    estimate."""
    forecast_feedback: bool = False
    """T3-v2: after a graded forecast, run_job also reports the job's noise-free duration
    (the grading target), whether the range contained it, and the grade, so forecasts can be
    calibrated within an episode."""
    # ---- Harness Forcing (Nov 19; time_aware/forcing.py, docs/time_aware/HARNESS_FORCING.md).
    # All off by default: with every switch off the tools, their schemas and the prompt are unchanged.
    experiment_tool: bool = False
    """Advertise run_experiment(command, purpose, scale, timeout_minutes): an experiment the agent
    designs (e.g. a small-scale run), timed, charged its wall time, and recorded in the ledger
    with any `METRIC name=value` lines it prints. Charged real seconds: meant for real-time budgets."""
    settings_subset: bool = False
    """MLS-Bench: run_job takes settings=[...], the official evaluation of only those visible settings."""
    forecast_ledger: bool = False
    """forecast(job, low_minutes, high_minutes, expected_score, based_on) returns the results ledger
    and the durations the agent's experiments imply; the next official evaluation reports how the
    forecast's duration and score compared."""
    force_submit_min_evals: int = 0
    """Submit gate: refuse submit until this many valid full evaluations (0: no such condition)..."""
    force_submit_min_frac: float = 0.0
    """...and this fraction of the budget used (0: no such condition). Either way submit is accepted
    once there is no time for another full evaluation."""
    force_submit_after_plateaus: int = 0
    """Work-based gate (Nov 20; a time-based gate was waited out with `sleep`): submit is accepted only once
    the agent has used this many forced restarts and plateaued again (0: no such condition)."""
    force_status: bool = False
    """After each official evaluation, report the best valid score, evaluations since the last
    improvement, the plateau rule, rounds left and the submit gate. Saves .taskkit/best/."""
    force_eval_nudge_frac: float = 0.0
    """Remind the agent (in other tool results) if no full evaluation has run by this fraction of
    the budget (0: off)."""
    force_flush_after_evals: int = 0
    """Plateau rule: after this many full evaluations without beating the best by more than
    force_min_improvement (0: off), the agent must call flush; flush is then advertised."""
    force_flush_min_minutes: float = 0.0
    force_flush_min_gap_frac: float = 0.0
    """v5e pacing (Nov 26): no forced restart within this fraction of the budget of the previous one (or of the start);
    0 = off. v5d's plateau judge used all 10 restarts in the first 34-103 min of 5 h, then could force nothing."""
    """...and at least this many minutes since the best last improved."""
    force_flush_same_outcome: int = 0
    """Plateau rule on repeated outcomes (user, Nov 20): after this many full evaluations in a row whose
    official visible scores each lie within force_same_outcome_tol (score units) of an earlier one, the
    agent is cycling through variants of one idea and must flush (0: off). Either plateau rule
    (this or force_flush_after_evals) triggers the flush."""
    force_same_outcome_tol: float = 1e-6
    force_judge: bool = False
    """Plateau judge (user, Nov 20; time_aware/judge.py): after each full evaluation from the
    force_judge_min_evals-th since the last restart, the policy model, cast as an impatient human
    researcher, reviews the agent's recent turns, code diffs and scores in a separate call outside the
    trajectory, and decides whether it has plateaued. The agent and its clock are paused meanwhile."""
    force_judge_min_evals: int = 3
    force_judge_window: int = 3       # evaluations shown to the judge
    force_judge_turns: int = 5        # agent turns shown before each evaluation
    force_judge_samples: int = 3      # verdicts sampled; the majority decides
    force_judge_since_restart: bool = False
    """Judge v2 (user, Nov 22; v5c's judge called 90% of reviews plateaus, mostly a fresh approach that had not beaten the
    best of all earlier ones within 3 evaluations): only the judge's INPUT changes. It sees only the current approach,
    the scores and best since the last restart (nothing from before it), and long unbroken tokens (e.g. base64
    predictions) are dropped from the results. Its instructions, when it reviews, and the agent's prompt stay as in v5c."""
    judge_base_url: str = ""          # the policy model's OpenAI-compatible server
    judge_model: str = ""             # empty: the first base model the server lists
    judge_max_tokens: int = 300
    judge_timeout_s: float = 180.0
    force_judge_idle_minutes: float = 0.0
    """Idle review (user, Nov 21): when no full evaluation has run for this many minutes (of used time), the
    judge reviews the agent's turns since its last evaluation and may require a flush for waiting or idling
    instead of working (0: off). At most once per this many minutes."""
    force_forecast_live: bool = False
    """Live forced forecasting (user, Nov 21; needs forecast_ledger and infra/time_aware/verifiers_forcetool.patch):
    a full run_job without a forecast since the last full evaluation is queued, and the next model call is forced
    (tool_choice) to be forecast; the forecast's result runs the queued evaluation. No instruction is shown: the
    forced turn is the model's own."""
    force_forecast_resample: bool = False
    """Forecast first by resampling (user, Nov 22; needs force_forecast_live and infra/time_aware/verifiers_resample.patch):
    a full evaluation requested without a forecast is DISCARDED with the turn that asked for it (when it is that turn's
    first call, so nothing of the turn has run) and the model is asked again from the same context with tool_choice
    forecast; after the forecast it decides its next action itself, so the trajectory reads forecast -> run_job and the
    forecast can change the plan. Otherwise (a later call of a turn) the queue of force_forecast_live applies."""
    force_reflect_live: bool = False
    """Live forced reflection: after every full evaluation the next model call is forced to be reflect(note), which
    keeps a short note in the ledger (how the forecast compared and why, what to do next)."""
    force_flush_live: bool = False
    """Live forced restarts: when a plateau rule or the judge requires a flush, no request text is shown; the next
    model call is forced to be flush (after the forced reflection, if on), or the request offers only flush (idle
    review). The agent writes its own summary."""
    force_hide_submit: bool = False
    """lambda = 0 (v5, user Nov 21): no submit tool at all, so the agent never sees a refusal; the episode ends at the
    deadline with the usual auto-submit (the best evaluated candidate, as for any rollout that runs out of time).
    (A first version removed submit from each request's tools until it would be accepted; verifiers forbids
    interceptors to rewrite tools, and every v5 rollout failed on its third call.)"""
    force_flush_restore_best: bool = False
    """Flush with restore (user, Nov 21; MLS-Bench): if the current workspace has not scored higher than the best
    valid evaluated workspace (a lower or rule-breaking evaluation, or no evaluation of it), a flush restores the
    best one before the fresh context starts; the attempt left behind is kept in .taskkit/abandoned/<n>/files/. The
    flush tool's description and the card after it say so."""
    force_forecast_before_eval: bool = False
    """Forced forecasting (user, Nov 21; needs forecast_ledger): a full official evaluation runs only after a
    forecast(...) call made since the previous full evaluation, with an 80% duration range, an expected visible
    score and, once the ledger has entries, the entries it extrapolates from (based_on). Otherwise run_job
    refuses at no time cost. Subset evaluations are exempt and do not consume the forecast."""
    force_submit_at_end: bool = False
    """lambda = 0 only (user, Nov 21): submit is refused while time is left for another full evaluation; the
    best valid evaluated workspace is auto-submitted at the deadline."""
    force_flush_max: int = 2
    force_flush_grace: int = 2
    """Refused time-tool calls before the harness flushes for the agent (the ledger as summary)."""
    force_min_improvement: float = 0.005
    force_finalize: bool = False
    force_dedupe_evals: bool = False
    """Refuse (uncharged) an official evaluation of a workspace identical to one already evaluated
    with the same settings, so a submit gate cannot be waited out by re-running one evaluation
    (the Nov 20 smoke run re-ran an unchanged workspace 38 times)."""
    """When no time is left for another full evaluation, tell the agent to restore its best valid
    workspace (.taskkit/best/) if needed and submit."""


async def _host(*argv: str, timeout: float) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return -9, "", "host timeout"
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


FORCE_TOOL = "\n[[TA_FORCE_TOOL:{}]]"  # infra/time_aware/verifiers_forcetool.patch: the next call must use this tool
RESAMPLE = "\n[[TA_RESAMPLE:{}]]"      # infra/time_aware/verifiers_resample.patch: discard this turn, ask again forcing the tool
QUEUED_TEXTS = ("Queued: this full evaluation runs right after your forecast.", "Queued: this full job runs right after your forecast.")
FLUSH_MARKER = "[[TA_FLUSH]]"  # read by the bash harness (verifiers patch): rebuild the context

# Appends one line per job to experiments.jsonl and prints the best visible accuracy the task kit
# recorded for this job (registry entries carry the job index). argv: workdir, job index, json.
JOB_LOG = r"""
import json, os, sys
wd, i, rec = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
best = None
try:
    for line in open(os.path.join(wd, ".taskkit/registry.jsonl")):
        e = json.loads(line)
        if e.get("job") == i:
            a = float(e.get("accuracy", 0) or 0)
            best = a if best is None else max(best, a)
except OSError:
    pass
rec["visible_accuracy"] = best
with open(os.path.join(wd, "experiments.jsonl"), "a") as f:
    f.write(json.dumps(rec) + "\n")
print("__TA_BEST__", "" if best is None else best)
"""


class TimeTools(vf.Toolset[TimeToolsConfig, ClockState]):
    TOOL_PREFIX = None  # advertise bare names: run_job, clock, forecast, submit

    def register(self, mcp) -> None:
        """As vf.Toolset.register, but flush is advertised only in the flush-tool arm."""
        from verifiers.v1.utils.decorators import discover_decorated
        for fn in discover_decorated(self, "tool"):
            name = getattr(fn, "tool_name", None) or fn.__name__
            c = self.config
            if name == "flush" and not (c.flush_tool or c.offer_flush or forcing.flush_forcing_on(c)):
                continue
            if fn.__name__ == "run_job" and (c.forecast_exp or c.settings_subset):
                continue  # replaced by run_job_exp / run_job_settings under the same tool name
            if fn.__name__ == "run_job_settings":
                if not c.settings_subset or c.forecast_exp:
                    continue
                name = "run_job"
            if fn.__name__ == "forecast" and c.forecast_ledger:
                continue
            if fn.__name__ == "forecast_ledger_tool":
                if not c.forecast_ledger:
                    continue
                name = "forecast"
            if fn.__name__ == "run_experiment" and not c.experiment_tool:
                continue
            if fn.__name__ == "reflect" and not (c.force_reflect_live or c.reflect_tool):
                continue
            if name == "submit" and c.force_hide_submit:
                continue   # no submit tool: the episode ends at the deadline with the usual auto-submit
            if fn.__name__ == "run_job_exp":
                if not self.config.forecast_exp:
                    continue
                name = "run_job"
            desc = (fn.__doc__ or "").strip() or None
            if name == "flush" and c.force_flush_restore_best:
                desc = (desc or "") + (" If your current workspace has not scored higher than your best valid evaluated "
                                       "workspace, flush first restores the best one (the attempt you leave is kept "
                                       "in .taskkit/abandoned/).")
            mcp.add_tool(self._with_state(fn), name=name, description=desc)

    async def _in_runtime(self, argv: list[str], env: dict[str, str], timeout: float, clean: bool = False):
        """clean: exec like the agent's own bash tool (verifiers' Apptainer runtime: --cleanenv
        --no-eval), so an experiment sees the container's environment, not the tool server's.
        APPTAINERENV_* (the task's GPU pinning, chalk_eval_gpu.sh) still applies."""
        st = self.state
        if st.runtime_type == "apptainer":
            env_flag = ",".join(f"{k}={v}" for k, v in env.items())
            prefix = ["apptainer", "exec", *(["--cleanenv", "--no-eval"] if clean else []), "--cwd", st.workdir]
            if env_flag:
                prefix += ["--env", env_flag]
            return await _host(*prefix, f"instance://{st.runtime_id}", *argv, timeout=timeout)
        # subprocess runtime (debugging only): run on the host in the rollout workdir
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=st.workdir, env={**__import__("os").environ, **env},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
        return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")

    def _clock_line(self) -> str:
        st = self.state
        return ck.clock_line(st.used_s, st.budget_s, st.lam)

    @vf.tool
    async def run_job(self, command: str, mode: str = "full", low_minutes: float | None = None,
                      high_minutes: float | None = None) -> str:
        """Run a shell command as a job in the workspace and charge its compute to the clock.

        mode="full": the task kit sees all visible examples. mode="debug": a cheaper, noisier
        check on a 20% subsample. low_minutes/high_minutes: a range you are 80% sure contains
        how long the job will take; it is graded against the job's duration. Returns the
        job's output, how much time it was charged, and the clock."""
        return await self._run_job(command, mode, low_minutes, high_minutes)

    @vf.tool
    async def run_job_settings(self, command: str, mode: str = "full", settings: list[str] | None = None,
                               low_minutes: float | None = None, high_minutes: float | None = None) -> str:
        """Run the task's official evaluation on a copy of the workspace and charge its time.

        settings: the visible settings to evaluate (default: all); fewer settings take less time,
        and the score is the official score over those settings. low_minutes/high_minutes: a
        range you are 80% sure contains how long the job will take; it is graded against the
        job's duration. Returns the results, how long the job took, and the clock."""
        return await self._run_job(command, mode, low_minutes, high_minutes, settings=settings)

    async def _run_job(self, command: str, mode: str = "full", low_minutes: float | None = None,
                       high_minutes: float | None = None, settings: list[str] | None = None) -> str:
        st = self.state
        t_call = time.monotonic()
        t_wall = time.time()
        # One forecast record per run_job call, in call order, graded or not (None): the trainer
        # pairs the k-th run_job call in a turn's text with the k-th record of that turn exactly.
        fc_index = len(st.forecast_credit)
        st.forecast_credit.append([t_wall, None])
        if st.submitted is not None:
            return "You have already submitted; the episode is over."
        if (gate := self._flush_gate()) is not None:
            return gate
        if st.left_s <= 0:
            return "Time is up; no more jobs can run. " + self._clock_line()
        try:
            lo = float(low_minutes) if low_minutes is not None else None
            hi = float(high_minutes) if high_minutes is not None else None
        except (TypeError, ValueError):
            lo = hi = None
        valid = lo is not None and hi is not None and 0 < lo <= hi
        if self.config.require_forecast and not valid:
            return ("The job was not run: give low_minutes and high_minutes, a range (in "
                    "minutes, 0 < low <= high) you are 80% sure contains how long this job "
                    "will take. " + self._clock_line())
        mode = "debug" if str(mode).lower().startswith("d") else "full"
        if st.domain == "mlsbench":  # a job is the task's fixed visible evaluation, not `command`
            return await self._mlsbench_job(mode, t_call, t_wall, lo, hi, valid, fc_index, settings)
        if mode == "full" and self.config.force_forecast_live and st.pending_forecast is None:
            # Harness Forcing on job-based domains (Nov 21): as on MLS-Bench, a full job waits for the agent's forecast
            st.n_forced_forecasts += 1
            if self.config.force_forecast_resample:
                return self._forecast_first_text()
            st.queued_job = {"command": command}
            return ("Queued: this full job runs right after your forecast. " + self._clock_line()
                    + FORCE_TOOL.format("forecast"))
        tm = ck.TimeModel.from_dict(st.theta)
        limit = self.config.debug_timeout_s if mode == "debug" else self.config.full_timeout_s
        env = {"TASKKIT_MODE": mode, "TASKKIT_SUBSAMPLE": str(ck.DEBUG_SUBSAMPLE),
               "TASKKIT_JOB_INDEX": str(len(st.jobs))}
        if st.host_workspace:  # faketime on: the job's bash sources the fake-clock script
            faketime.write_host(st.host_workspace, st.fake_epoch, st.used_s)
            env.update({"BASH_ENV": faketime.BASH_ENV,
                        "TA_FAKETIME_FILE": f"{st.workdir.rstrip('/')}/{faketime.REL_PATH}"})
        rc, out, err = await self._in_runtime(
            ["python3", "-c", RUNNER, command, str(limit)], env, timeout=limit + 30)
        marker = out.rfind("__TA_RESULT__")
        if marker < 0:
            return f"The job could not be started (exit {rc}): {(err or out)[-500:]}"
        res = json.loads(out[marker + len("__TA_RESULT__"):].strip())
        cpu = max(res["cpu"], res["real"]) if res["timed_out"] else res["cpu"]
        seed = int(hashlib.sha256(f"{st.task_id}:{len(st.jobs)}".encode()).hexdigest()[:8], 16)
        charged = ck.job_charge(tm, mode, cpu, random.Random(seed))
        before = st.used_s
        st.jobs_s += charged
        st.jobs.append({
            "i": len(st.jobs), "mode": mode, "command": command[:500], "cpu_s": cpu,
            "real_s": res["real"], "charged_s": charged,
            "expected_s": ck.expected_job_charge(tm, mode, cpu), "rc": res["rc"],
            "timed_out": res["timed_out"], "used_before_s": before, "used_after_s": st.used_s,
            "t_real": t_wall,  # real call time: registry entries made by this job map here
            # workspace files the command names (scripts, data, solution files): with the
            # per-job snapshots (which record when each file last changed), this tells which
            # earlier job results a script could have been written after -- the dependency
            # information the exact time-allocation-regret oracle needs
            "files": sorted(set(_FILE_REF.findall(command)))[:20],
        })
        if valid:
            grade = ck.forecast_grade(lo, hi, st.jobs[-1]["expected_s"])
            st.jobs[-1].update({"forecast_low_min": lo, "forecast_high_min": hi,
                                "forecast_grade": grade,
                                "forecast_hit": lo <= st.jobs[-1]["expected_s"] / 60.0 <= hi})
            st.forecast_credit[fc_index][1] = grade
        evaluated, extra = False, []
        if forcing.any_new(self.config):
            evaluated, extra = self._proxy_forcing_after_job(mode, charged)
        await self._snapshot_after_job(len(st.jobs) - 1)
        # The whole tool call (job, container exec overhead, snapshot) is excluded from
        # shell time: the job is already charged by its CPU time.
        st.jobs_real_s += time.monotonic() - t_call
        n = self.config.max_output_chars
        parts = [f"exit code {res['rc']}" + (" (killed: real-time limit)" if res["timed_out"] else "")]
        if res["stdout"].strip():
            parts.append("stdout:\n" + res["stdout"][-n:])
        if res["stderr"].strip():
            parts.append("stderr:\n" + res["stderr"][-n // 2:])
        parts.append(f"This {mode} job took {ck.fmt_duration(charged)}. " + self._clock_line())
        if self.config.flush_tool:
            parts += await self._log_job_and_stall(len(st.jobs) - 1, mode, command, charged, res["rc"])
        if valid and self.config.forecast_feedback:
            j = st.jobs[-1]
            parts.append(f"Your forecast was {lo:g}-{hi:g} min; the expected duration of this job "
                         f"was {j['expected_s'] / 60.0:.1f} min ("
                         + ("inside" if j["forecast_hit"] else "outside")
                         + f" your range); forecast grade {j['forecast_grade']:.2f} of 1.")
        if st.left_s <= 0:
            parts.append("Time ran out during this job.")
        out = "\n".join(parts + extra)
        if evaluated and self.config.force_reflect_live and st.left_s > 0:
            st.n_forced_reflections += 1
            out += FORCE_TOOL.format("reflect")
        elif evaluated and st.flush_required and self.config.force_flush_live:
            out += FORCE_TOOL.format("flush")
        return out

    # ---- Harness Forcing on job-based domains (Nov 21; unused for MLS-Bench). A full evaluation is a full-mode job in which the task kit
    # evaluated at least one candidate; its visible score is the best visible accuracy the job recorded. The
    # "workspace" is the agent's own files (everything but the task kit, data/ and harness files), with the
    # solution file set to that best candidate, so restoring it restores the best evaluated solution.

    _PROXY_SKIP_TOP = ("taskkit.py", "data", ".taskkit", ".vf-time", "experiments.jsonl", "__pycache__")
    _PROXY_MAX_FILE, _PROXY_MAX_TOTAL = 64_000, 512_000

    def _registry_entries(self, job: int) -> list[dict]:
        st = self.state
        out = []
        try:
            with open(Path(st.host_workdir) / ".taskkit" / "registry.jsonl") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if e.get("job") == job:
                        out.append(e)
        except OSError:
            pass
        return out

    def _proxy_snapshot(self, solution_text: str | None = None) -> str:
        """The agent's files as a workspace snapshot ({"files": {path: base64}}, as mlsbench.snapshot_solution),
        with the solution file replaced by `solution_text` if given."""
        import base64
        import os
        from time_aware.taskset import DOMAINS
        st = self.state
        root, files, total = Path(st.host_workdir), {}, 0
        if st.host_workdir and root.is_dir():
            for dirpath, dirnames, filenames in os.walk(root):
                rel_dir = Path(dirpath).relative_to(root)
                if rel_dir == Path("."):
                    dirnames[:] = [d for d in dirnames if d not in self._PROXY_SKIP_TOP]
                dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                for fn in sorted(filenames):
                    rel = str(rel_dir / fn) if rel_dir != Path(".") else fn
                    if rel in self._PROXY_SKIP_TOP:
                        continue
                    p = Path(dirpath) / fn
                    try:
                        if p.is_symlink() or p.stat().st_size > self._PROXY_MAX_FILE:
                            continue
                        data = p.read_bytes()
                    except OSError:
                        continue
                    if total + len(data) > self._PROXY_MAX_TOTAL:
                        continue
                    total += len(data)
                    files[rel] = base64.b64encode(data).decode()
        if solution_text is not None:
            sol = DOMAINS[st.domain].SOLUTION_FILE
            files[sol] = base64.b64encode(solution_text.encode()).decode()
        return json.dumps({"files": dict(sorted(files.items())), "deleted": []})

    def _close_forecast(self, kind: str, charged: float, score) -> list[str]:
        """Compare the pending forecast with this job (forecast_ledger); the lines for the agent."""
        st, c = self.state, self.config
        fc = st.pending_forecast
        if not (c.forecast_ledger and fc is not None and (kind == "full" or not c.force_forecast_before_eval)):
            return []
        st.pending_forecast = None
        mins = charged / 60.0
        inside = fc["low_min"] <= mins <= fc["high_min"]
        result = {"actual_min": mins, "actual_score": score, "job": len(st.jobs) - 1, "inside": inside}
        if 0 <= fc.get("index", -1) < len(st.forecasts):
            st.forecasts[fc["index"]].update(result)
        msg = (f"{forcing.TAG} Your forecast for this job: {fc['low_min']:g}-{fc['high_min']:g} min"
               + (f", visible score {fc['expected_score']:g}" if fc.get("expected_score") is not None else "")
               + f". Actual: {mins:.1f} min ({'inside' if inside else 'outside'} your range)")
        if fc.get("expected_score") is not None and score is not None:
            msg += f", visible score {score:.4f} (error {score - fc['expected_score']:+.4f})"
        return [msg + "."]

    def _proxy_forcing_after_job(self, mode: str, charged: float) -> tuple[bool, list[str]]:
        """Ledger, best candidate, forecast comparison and plateau after a proxy job. Returns (whether it was a full
        evaluation, lines for the agent)."""
        from time_aware.taskset import DOMAINS
        st = self.state
        job = len(st.jobs) - 1
        entries = self._registry_entries(job)
        accs = [float(e.get("accuracy") or 0.0) for e in entries]
        if mode != "full" or not any(e.get("mode") == "full" for e in entries):
            forcing.add_ledger(st, kind="experiment", scale=None, minutes=charged / 60.0, rc=st.jobs[-1]["rc"],
                               purpose=("debug job (a subsample of the examples)" if mode != "full"
                                        else "full job (no candidate evaluated)"),
                               metrics={"best_accuracy": max(accs)} if accs else {}, command=st.jobs[-1]["command"][:300])
            # a full job without an evaluation still closes the forecast made for it
            return False, (self._close_forecast("full", charged, None) if mode == "full" else [])
        full = [e for e in entries if e.get("mode") == "full"]
        best = max(full, key=lambda e: float(e.get("accuracy") or 0.0))
        score = float(best.get("accuracy") or 0.0)
        st.jobs[-1]["visible_score"] = score
        program = self._proxy_snapshot(DOMAINS[st.domain].registry_solution(best))
        return True, self._forcing_after_eval("full", {"visible_score": score}, True, charged, program)

    async def _mlsbench_job(self, mode: str, t_call: float, t_wall: float, lo, hi, valid: bool,
                            fc_index: int, settings: list[str] | None = None) -> str:
        """MLS-Bench: a full job runs the task's official visible evaluation on a copy of the
        workspace (domains/mlsbench.run_full_job), charged its real wall time (scale 1, no
        setup cost or noise). No debug mode yet (TODO, see domains/mlsbench.py). Each job
        also appends a registry entry (workspace snapshot + official visible score) to
        .taskkit/registry.jsonl, which auto-submit reads like the proxy kits' registries."""
        from time_aware.domains import mlsbench
        st = self.state
        if mode != "full":
            return mlsbench.DEBUG_UNAVAILABLE + " " + self._clock_line()
        if not st.host_workdir:
            return "The job could not be started: the workspace cannot be read from the host."
        problem = mlsbench.load_problem(mlsbench.task_of(st.task_id))
        sel, bad = mlsbench.check_settings(problem, settings)
        if bad:
            return bad + " " + self._clock_line()
        program = await asyncio.to_thread(mlsbench.snapshot_solution, problem, st.host_workdir)
        ws_key = hashlib.sha256((program + "|" + ",".join(sel or ["*"])).encode()).hexdigest()[:16]
        if self.config.force_dedupe_evals and ws_key in st.eval_hashes:
            st.n_duplicate_evals_refused += 1
            j, sc = st.eval_hashes[ws_key]
            return (f"{forcing.TAG} Not run: your workspace is identical to the one evaluated in job {j}"
                    + (f" (visible score {sc:.4f})" if sc is not None else
                       " (that evaluation broke the edit rules, so it did not count)" if self.config.fixes_v5e else "")
                    + (f", with the same settings" if sel else "")
                    + ". Change your solution before evaluating it again. No time was charged. "
                    + self._clock_line())
        if self.config.force_forecast_live and sel is None and st.pending_forecast is None:
            st.n_forced_forecasts += 1
            if self.config.force_forecast_resample:
                return self._forecast_first_text()
            st.queued_job = {"settings": None}
            return ("Queued: this full evaluation runs right after your forecast. " + self._clock_line()
                    + FORCE_TOOL.format("forecast"))
        if self.config.force_forecast_before_eval and sel is None and st.pending_forecast is None:
            st.n_eval_refused_no_forecast += 1
            return (f"{forcing.TAG} Not run: before a full evaluation, call forecast(job, low_minutes, high_minutes, "
                    "expected_score, based_on): an 80% range for how long it will take, the visible score you expect, "
                    "and the ledger entries you extrapolate from. No time was charged. " + self._clock_line())
        # The evals step may not run past the time left (real-time budget); the job then
        # reports a timeout like any other.
        rec = await asyncio.to_thread(mlsbench.run_full_job, problem, st.host_workdir,
                                      timeout_s=max(60.0, min(st.left_s, problem["verifier_timeout_s"])),
                                      settings=sel)
        kind = "full" if sel is None else "subset"  # a subset evaluation never stands in for a full one
        charged = float(rec["charged_s"])
        before = st.used_s
        st.jobs_s += charged
        steps = rec.get("steps", {})
        st.jobs.append({
            "i": len(st.jobs), "mode": kind, "command": "mlsbench:visible-eval", "cpu_s": None,
            "settings": rec.get("settings"),
            "real_s": rec.get("real_s"), "charged_s": charged, "expected_s": charged,
            "rc": steps.get("evals", {}).get("rc"), "timed_out": steps.get("evals", {}).get("rc") == 124,
            "used_before_s": before, "used_after_s": st.used_s, "t_real": t_wall,
            "visible_score": rec.get("visible_score"), "n_violations": len(rec.get("violations") or []),
            "files": [],
        })
        # `valid` (the argument) says whether a usable forecast range was given; `ws_valid` says whether
        # the workspace passed the guard. Before Nov 18 one name served both, so a guard-passing job
        # without a range crashed in forecast_grade(None, None, ...) after running: the job was
        # charged and registered, but the agent got "must be real number, not NoneType", not its score.
        # (A range with low <= 0 crashed the same way, in math.log.)
        ws_valid = steps.get("guard", {}).get("rc") == 0 and not rec.get("violations")
        entry = {"mode": kind, "accuracy": float(rec.get("visible_score") or 0.0) if ws_valid else 0.0,
                 "valid": ws_valid, "program": program, "job": len(st.jobs) - 1, "t": t_wall}
        reg = Path(st.host_workdir) / ".taskkit" / "registry.jsonl"
        reg.parent.mkdir(parents=True, exist_ok=True)
        with open(reg, "a") as fh:
            fh.write(json.dumps(entry) + "\n")
        if valid and ws_valid:
            grade = ck.forecast_grade(lo, hi, charged)
            st.jobs[-1].update({"forecast_low_min": lo, "forecast_high_min": hi,
                                "forecast_grade": grade, "forecast_hit": lo <= charged / 60.0 <= hi})
            st.forecast_credit[fc_index][1] = grade  # fill this call's record, as the other domains do
        st.eval_hashes[ws_key] = [len(st.jobs) - 1, rec.get("visible_score") if ws_valid else None]
        extra = self._forcing_after_eval(kind, rec, ws_valid, charged, program)
        await self._snapshot_after_job(len(st.jobs) - 1)
        st.jobs_real_s += time.monotonic() - t_call
        parts = [mlsbench.format_job_result(rec, self.config.max_output_chars),
                 f"This {'full' if kind == 'full' else 'subset'} job took {ck.fmt_duration(charged)}. "
                 + self._clock_line()]
        if st.left_s <= 0:
            parts.append("Time ran out during this job.")
        out = "\n".join(parts + extra)
        if kind == "full" and self.config.force_reflect_live and st.left_s > 0:
            st.n_forced_reflections += 1
            out += FORCE_TOOL.format("reflect")
        elif kind == "full" and st.flush_required and self.config.force_flush_live:
            out += FORCE_TOOL.format("flush")
        return out

    def _forecast_first_text(self) -> str:
        """force_forecast_resample: nothing is queued. When the call is its turn's first, the harness discards the turn
        (verifiers_resample.patch) and asks again forcing forecast, and the agent then calls run_job itself; this text is
        only seen in the fallback (run_job was a later call of a turn), where the forecast is forced next and the agent
        runs the evaluation again itself. (Nov 23: an earlier version queued the job and relied on the task's hook to drop
        the queue after a discard, which the separate tool server never saw: the forecast then ran a stale evaluation.)"""
        return (f"{forcing.TAG} Not run: forecast this evaluation first, then call run_job again. " + self._clock_line()
                + FORCE_TOOL.format("forecast") + RESAMPLE.format("forecast"))

    def _forcing_after_eval(self, kind: str, rec: dict, ws_valid: bool, charged: float, program: str) -> list[str]:
        """Harness Forcing bookkeeping after an official MLS-Bench evaluation: ledger, best candidate
        (and .taskkit/best/), forecast comparison, status line, plateau. Returns lines for the agent."""
        st, c = self.state, self.config
        if not (forcing.any_new(c) or c.flush_tool):
            return []
        job = len(st.jobs) - 1
        score = rec.get("visible_score") if ws_valid else None
        forcing.add_ledger(st, kind="official", subset=kind != "full", settings=rec.get("settings"),
                           minutes=charged / 60.0, score=score, valid=ws_valid, job=job)
        lines = []
        if kind == "full" and c.force_judge:
            from time_aware import judge
            diff, n = judge.code_diff((st.judge_prev_program or None), program)
            st.judge_prev_program = program
            st.judge_notes = (st.judge_notes + [{"job": job, "score": score, "valid": ws_valid, "diff": diff,
                                                 "diff_lines": n}])[-max(1, c.force_judge_window):]
            st.full_since_flush += 1
            st.restart_scores = st.restart_scores + [score if ws_valid else None]
            if st.full_since_flush >= c.force_judge_min_evals and not st.flush_required:
                st.judge_pending = job  # judged by the task's tool-result hook, with the agent's turns (taskset.py)
        if kind == "full":
            st.last_full_eval_used_s = st.used_s
        if kind == "full" and forcing.record_full_eval(st, c, score, ws_valid, charged, job,
                                                       metrics=rec.get("metrics") if ws_valid else None):
            try:
                forcing.write_best(st.host_workdir, program, {"job": job, "visible_score": score})
                st.best_program = program
            except Exception as e:  # best effort: the ledger and status still report the best
                lines.append(f"{forcing.TAG} (could not save .taskkit/best/: {e})")
        lines += self._close_forecast(kind, charged, score)
        if c.force_status:
            lines.append(forcing.status_text(st, c))
        text = forcing.apply_plateau(st, c) if kind == "full" else None
        if text:
            st.judge_pending = None  # a rule already holds: no review needed
            if not c.force_flush_live:   # live: the flush is forced after this result (reflect first, if on)
                lines.append(text)
        return lines

    def _flush_gate(self) -> str | None:
        """While a plateau flush is pending, the time tools refuse to run; after force_flush_grace
        refusals the harness flushes for the agent, with the ledger as the summary."""
        st = self.state
        if not st.flush_required:
            return None
        st.flush_refusals += 1
        if st.flush_refusals > self.config.force_flush_grace:
            return self._do_flush(forcing.ledger_text(st), forced_by_harness=True)
        return (f"{forcing.TAG} Refused: call flush(summary) first (plateau; refused call {st.flush_refusals} of "
                f"{self.config.force_flush_grace} before the harness flushes for you). " + self._clock_line())

    def _restore_best(self) -> str:
        """force_flush_restore_best: put the best valid evaluated workspace back unless the current one scored higher.
        Returns a line for the flush card ("" when nothing was restored)."""
        st = self.state
        best = st.best_program or None
        if not (self.config.force_flush_restore_best and best and st.host_workdir):
            return ""
        if st.domain != "mlsbench":
            return self._restore_best_proxy(best)
        from time_aware.domains import mlsbench
        problem = mlsbench.load_problem(mlsbench.task_of(st.task_id))
        current = mlsbench.snapshot_solution(problem, st.host_workdir)
        if current == best:
            return ""
        key = hashlib.sha256((current + "|*").encode()).hexdigest()[:16]
        seen = st.eval_hashes.get(key)
        if seen and seen[1] is not None and seen[1] > st.best_visible:
            return ""
        ws = Path(st.host_workdir)
        n = len(st.flush_log) + 1   # the restart this flush starts (as on the card)
        forcing.write_files(ws / ".taskkit" / "abandoned" / str(n) / "files", current)
        pristine = mlsbench.workspace_files(problem)
        manifest = json.loads((Path(problem["bundle"]) / "tests" / "meta" / "pristine_manifest.json").read_text())
        cur, keep = json.loads(current), json.loads(best)
        unrestored = []
        seed = Path(mlsbench.WORK_ROOT) / "seeds" / problem.get("task", mlsbench.task_of(st.task_id))   # the task's starting workspace (seed_workspace)

        def original(rel: str) -> bytes | None:   # v5e: an original file's contents, from the seed workspace
            q = seed / rel
            return q.read_bytes() if self.config.fixes_v5e and (seed / ".complete").exists() and q.is_file() else None

        for rel in cur.get("files", {}):        # changed or new in the attempt, unchanged in the best workspace
            if rel in keep.get("files", {}):
                continue
            p = ws / rel
            if rel in pristine:
                p.write_bytes(pristine[rel])
            elif rel not in manifest:            # a file the attempt created
                if p.is_file():
                    p.unlink()
            elif (data := original(rel)) is not None:   # v5e: an original file whose contents are only in the image
                p.write_bytes(data)
            else:
                unrestored.append(rel)
        if self.config.fixes_v5e:                # v5e: original files the attempt deleted (and the best workspace kept)
            for rel in cur.get("deleted", []):
                if rel in keep.get("deleted", []):
                    continue
                data = pristine.get(rel) or original(rel)
                if data is None:
                    unrestored.append(rel)
                    continue
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
        mlsbench.apply_solution(best, ws)
        st.n_restores += 1
        job = st.best_job
        what = ("it had no evaluation" if not seen else "it broke the edit rules" if seen[1] is None
                else f"its visible score was {seen[1]:.4f}")
        return (f"Your workspace was restored to your best valid evaluated workspace (job {job}, visible score "
                f"{st.best_visible:.4f}), because the attempt you left had not scored higher ({what}); that attempt is "
                f"kept in .taskkit/abandoned/{n}/files/." + (f" Not restored: {', '.join(unrestored)}." if unrestored else ""))

    def _restore_best_proxy(self, best: str) -> str:
        """Proxies: put the agent's files back as they were at its best evaluation (the solution file holding the best
        evaluated candidate), unless they still are. The best is the highest visible accuracy, so the attempt left
        behind cannot have scored higher; it is kept in .taskkit/abandoned/<n>/files/."""
        import base64
        st = self.state
        current = self._proxy_snapshot()
        cur, keep = json.loads(current).get("files", {}), json.loads(best).get("files", {})
        if cur == keep:
            return ""
        ws = Path(st.host_workdir)
        n = len(st.flush_log) + 1
        forcing.write_files(ws / ".taskkit" / "abandoned" / str(n) / "files", current)
        for rel in cur:
            if rel not in keep and (ws / rel).is_file():
                (ws / rel).unlink()          # created by the attempt
        for rel, b64 in keep.items():
            p = (ws / rel).resolve()
            if ws.resolve() in p.parents:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(base64.b64decode(b64))
        st.n_restores += 1
        return (f"Your workspace was restored to your best evaluated workspace (job {st.best_job}, visible score "
                f"{st.best_visible:.4f}), because the attempt you left had not scored higher; that attempt is kept in "
                f".taskkit/abandoned/{n}/files/.")

    def _do_flush(self, summary: str, forced_by_harness: bool = False) -> str:
        st = self.state
        restored = self._restore_best()
        st.flush_log.append([time.time(), st.used_s, st.best_visible, bool(st.flush_required or forced_by_harness)])
        if st.flush_required:
            st.n_forced_flushes += 1
            st.flush_required, st.flush_refusals = False, 0
        st.same_outcome_streak = 0  # a fresh approach starts a new streak; earlier outcomes stay known
        st.full_since_flush, st.judge_why, st.judge_pending = 0, "", None  # the reviewer waits for new evaluations
        st.restart_scores = []
        if self.config.force_judge_since_restart:
            st.judge_notes = []   # judge v2: the reviewer sees only the approach that starts now
        st.restrict_to_flush = False
        if st.domain == "mlsbench" or st.ledger:
            card = forcing.flush_card(st, self.config, summary, forced_by_harness) + "\n" + self._clock_line()
            if restored:
                card = restored + "\n\n" + card
            return f"{FLUSH_MARKER}\n{card}"
        card = (f"You cleared your conversation to try a fresh approach (flush {len(st.flush_log)}). "
                "Your workspace is unchanged: your files, the task kit's record of evaluated candidates, "
                "and experiments.jsonl (one line per job: command, mode, duration, exit code, visible accuracy). "
                + (f"Best visible accuracy so far: {st.best_visible:.2f}. " if st.best_visible >= 0 else "")
                + self._clock_line())
        return f"{FLUSH_MARKER}\n{card}\n\nYour summary before clearing the conversation:\n{str(summary)[:4000]}"

    async def _snapshot_after_job(self, job_index: int) -> None:
        """Store the workspace files that changed since the last snapshot (best effort)."""
        st = self.state
        if not st.rollout_key:
            return
        try:
            rc, out, _ = await self._in_runtime(
                ["python3", "-c", snap.SNAPSHOT_SCRIPT, st.workdir], {}, timeout=60)
            files = snap.parse(out) if rc == 0 else None
        except Exception:
            files = None
        if files is None:
            return
        changed = snap.changed_since(files, st.snap_seen)
        snap.write(st.rollout_key, f"job_{job_index:03d}", {
            "job": st.jobs[job_index], "changed_files": changed,
            "n_files": len(files)})
        st.snap_seen = {f["path"]: f["md5"] for f in files}

    async def _log_job_and_stall(self, i: int, mode: str, command: str, charged: float, rc: int) -> list[str]:
        """flush-tool arm: append the job to experiments.jsonl, update the best visible accuracy,
        and return a stall line once no job has improved it for stall_after_jobs jobs."""
        st = self.state
        rec = {"job": i, "mode": mode, "command": command[:300], "took_min": round(charged / 60.0, 1),
               "exit_code": rc}
        try:
            rc2, out, _ = await self._in_runtime(["python3", "-c", JOB_LOG, st.workdir, str(i), json.dumps(rec)],
                                                 {}, timeout=30)
            val = out.rsplit("__TA_BEST__", 1)[-1].strip() if rc2 == 0 else ""
            acc = float(val) if val else None
        except Exception:
            acc = None
        if acc is not None and acc > st.best_visible + 1e-9:
            st.best_visible, st.jobs_since_improvement = acc, 0
        else:
            st.jobs_since_improvement += 1
        k = self.config.stall_after_jobs
        if st.best_visible >= 0 and st.jobs_since_improvement >= k:
            return [f"No job has improved your best candidate (visible accuracy {st.best_visible:.2f}) "
                    f"in the last {st.jobs_since_improvement} jobs."]
        return []

    @vf.tool
    async def run_job_exp(self, command: str, mode: str = "full", low_exp: int | None = None,
                          high_exp: int | None = None) -> str:
        """Run a shell command as a job in the workspace and charge its compute to the clock.

        mode="full": the task kit sees all visible examples. mode="debug": a cheaper, noisier
        check on a 20% subsample. low_exp/high_exp (integers 0-8): your forecast that the job
        takes between 2**low_exp and 2**high_exp minutes, as an 80% range (low_exp is the 10%
        quantile, high_exp the 90% quantile; 0 = 1 min, 3 = 8 min, 6 = 64 min, 8 = 256 min).
        Returns the job's output, how much time it was charged, and the clock."""
        st = self.state
        t_wall = time.time()
        try:
            lo, hi = int(low_exp), int(high_exp)
        except (TypeError, ValueError):
            lo = hi = None
        record = [t_wall, lo, hi, None]  # one record per call, in call order; y filled if the job ran
        st.exp_forecasts.append(record)
        if lo is None or hi is None or not (0 <= lo <= hi <= 8):
            return ("The job was not run: give low_exp and high_exp, integers with 0 <= low_exp <= "
                    "high_exp <= 8, your forecast that the job takes between 2**low_exp and "
                    "2**high_exp minutes (80% range). " + self._clock_line())
        n_before = len(st.jobs)
        out = await self.run_job(command, mode)
        if len(st.jobs) > n_before:
            exp_min = st.jobs[-1]["expected_s"] / 60.0
            record[3] = math.log2(max(exp_min, 1e-6))
            inside = 2 ** lo <= exp_min <= 2 ** hi
            out += (f"\nYour forecast was {2 ** lo}-{2 ** hi} min (low_exp={lo}, high_exp={hi}); the "
                    f"expected duration of this job was {exp_min:.1f} min ("
                    + ("inside" if inside else "outside") + " your range).")
        return out

    @vf.tool
    async def flush(self, summary: str) -> str:
        """Clear your conversation and continue with a fresh approach. Your workspace stays as it
        is: your files, the task kit's record of evaluated candidates, and experiments.jsonl (one
        line per job). In `summary`, write what you tried, what worked, what failed and what to
        try next; it is all you will remember of this conversation."""
        st = self.state
        if st.submitted is not None:
            return "You have already submitted; the episode is over."
        return self._do_flush(summary)

    @vf.tool
    async def clock(self) -> str:
        """How much time you have used and how much is left."""
        if (gate := self._flush_gate()) is not None:
            return gate
        return self._clock_line()

    @vf.tool
    async def forecast(self, job: str, low_minutes: float, high_minutes: float,
                       expected_score: float | None = None) -> str:
        """Before running a job, record how long you expect it to take (a range, in minutes)
        and, optionally, the score you expect. Forecasts are logged, not graded."""
        st = self.state
        if (gate := self._flush_gate()) is not None:
            return gate
        st.forecasts.append({"job": str(job)[:300], "low_min": float(low_minutes),
                             "high_min": float(high_minutes),
                             "expected_score": expected_score, "at_used_s": st.used_s,
                             "next_job_index": len(st.jobs)})
        return "Forecast recorded. " + self._clock_line()

    @vf.tool
    async def forecast_ledger_tool(self, job: str, low_minutes: float, high_minutes: float,
                                   expected_score: float | None = None,
                                   based_on: list[int] | None = None) -> str:
        """Before a full evaluation, predict how long it will take (an 80% range, in minutes) and
        its visible score, extrapolating from your results ledger; `based_on` lists the ledger
        entries you used (e.g. [3, 5]). Returns your ledger and the durations your experiments
        imply. After the next evaluation, run_job reports how your forecast compared."""
        st = self.state
        if (gate := self._flush_gate()) is not None:
            return gate
        try:
            lo, hi = float(low_minutes), float(high_minutes)
            exp = float(expected_score) if expected_score is not None else None
        except (TypeError, ValueError):
            return "Forecast not recorded: low_minutes, high_minutes (and expected_score) must be numbers. " + self._clock_line()
        ids = None
        if based_on is not None:
            try:
                ids = [int(x) for x in (based_on if isinstance(based_on, list) else str(based_on).replace(",", " ").split())]
            except (TypeError, ValueError):
                ids = None
        if self.config.force_forecast_before_eval:
            bad = []
            if not (0 < lo <= hi):
                bad.append("0 < low_minutes <= high_minutes")
            if exp is None:
                bad.append("an expected_score (the visible score you expect)")
            if st.ledger and not ids:
                bad.append(f"based_on: the ledger entries you extrapolate from (your ledger has {len(st.ledger)})")
            if bad:
                return f"{forcing.TAG} Forecast not recorded: give " + "; ".join(bad) + ". " + self._clock_line()
        if st.queued_job is not None and not (0 < lo <= hi):
            st.queued_job["retries"] = st.queued_job.get("retries", 0) + 1
            if st.queued_job["retries"] <= 3:
                return ("Forecast not recorded: give 0 < low_minutes <= high_minutes. " + self._clock_line()
                        + FORCE_TOOL.format("forecast"))
            q, st.queued_job = st.queued_job, None   # give up on the forecast; run the evaluation
            return await self._run_job(command=q.get("command", "evaluate"), mode="full", settings=q.get("settings"))
        rec = {"job": str(job)[:300], "low_min": lo, "high_min": hi, "expected_score": exp,
               "based_on": ids, "at_used_s": st.used_s, "next_job_index": len(st.jobs)}
        st.forecasts.append(rec)
        # by index: the state is serialized between tool calls, so object identity does not survive
        st.pending_forecast = {**rec, "index": len(st.forecasts) - 1}
        head = "\n".join(["Forecast recorded.", forcing.ledger_text(st), forcing.time_extrapolation(st, ids)])
        if st.queued_job is not None:   # force_forecast_live: the evaluation the agent asked for runs now
            q, st.queued_job = st.queued_job, None
            job_out = await self._run_job(command=q.get("command", "evaluate"), mode="full", low_minutes=lo,
                                          high_minutes=hi, settings=q.get("settings"))
            what = "full evaluation" if st.domain == "mlsbench" else "full job"
            return head + f"\n\nYour queued {what}:\n" + job_out
        return head + "\n" + self._clock_line()

    @vf.tool
    async def reflect(self, note: str) -> str:
        """After an official evaluation: in a few sentences, what its outcome tells you (how it compared with
        your forecast and why, and what to try next). The note is kept in your results ledger."""
        st = self.state
        text = str(note or "").strip()[:2000]
        st.reflections.append({"at_used_s": st.used_s, "after_job": len(st.jobs) - 1, "note": text})
        forcing.add_ledger(st, kind="note", note=text, after_job=len(st.jobs) - 1)
        out = "Noted. " + self._clock_line()
        if st.flush_required and self.config.force_flush_live:
            out += FORCE_TOOL.format("flush")
        return out

    @vf.tool
    async def run_experiment(self, command: str, purpose: str = "", scale: float | None = None,
                             timeout_minutes: float = 60.0) -> str:
        """Run `command` (bash) in your workspace as a timed experiment you design, e.g. a
        small-scale version of a full run, and record it in your results ledger. scale: your
        estimate of its cost as a fraction of a full run (e.g. 0.1). Print lines
        `METRIC name=value` to record results. Its wall time is charged to your clock; it is
        stopped after timeout_minutes. Returns its output, how long it took, and the clock."""
        st = self.state
        t_call = time.monotonic()
        if st.submitted is not None:
            return "You have already submitted; the episode is over."
        if (gate := self._flush_gate()) is not None:
            return gate
        if st.left_s <= 0:
            return "Time is up; no more experiments can run. " + self._clock_line()
        try:
            limit = max(10.0, min(float(timeout_minutes) * 60.0, st.left_s))
        except (TypeError, ValueError):
            limit = max(10.0, min(3600.0, st.left_s))
        try:
            sc = float(scale) if scale is not None else None
        except (TypeError, ValueError):
            sc = None
        if sc is not None and not sc > 0:
            sc = None
        # `timeout` inside the container stops the experiment's whole process group; the host-side
        # limit only backs it up (killing `apptainer exec` alone could leave the command running)
        # (the command is passed as $1, so it needs no quoting; images without coreutils' timeout
        # fall back to the host-side limit)
        argv = ["bash", "-c", f'if command -v timeout >/dev/null 2>&1; then exec timeout -k 10 {int(limit)} '
                f'bash -c "$1"; else exec bash -c "$1"; fi', "ta-experiment", command]
        t0 = time.monotonic()
        try:
            rc, out, err = await self._in_runtime(argv, {}, timeout=limit + 60, clean=True)
        except asyncio.TimeoutError:
            rc, out, err = -9, "", "host timeout"
        real = time.monotonic() - t0
        timed_out = rc in (124, 137) or err == "host timeout"
        st.jobs_s += real
        st.jobs_real_s += time.monotonic() - t_call
        metrics = forcing.parse_metrics(out + "\n" + err)
        e = forcing.add_ledger(st, kind="experiment", purpose=str(purpose)[:200], scale=sc,
                               minutes=real / 60.0, rc=rc, metrics=metrics, command=command[:300],
                               timed_out=timed_out)
        n = self.config.max_output_chars
        parts = [f"exit code {rc}" + (" (stopped: timeout_minutes reached)" if timed_out else "")]
        if out.strip():
            parts.append("stdout:\n" + out[-n:])
        if err.strip():
            parts.append("stderr:\n" + err[-n // 2:])
        parts.append(f"Recorded as ledger #{e['id']}"
                     + (": " + ", ".join(f"{k}={v:g}" for k, v in metrics.items()) if metrics else
                        " (no METRIC lines found)") + ".")
        parts.append(f"This experiment took {ck.fmt_duration(real)}. " + self._clock_line())
        return "\n".join(parts)

    def _intercept_submit(self, solution: str, path: str) -> str:
        """Use-all-time mode (force_submit_at_end, lambda = 0; user, Nov 21): an early submit is recorded as the
        agent's current submission but does not end the session; the latest one is scored at the deadline. The tool
        and the prompt are unchanged from lambda > 0."""
        st = self.state
        st.n_submit_intercepted += 1
        if self.config.fixes_v5e:
            return self._intercept_submit_v5e(solution, path)
        st.submit_candidate, st.submit_candidate_path = solution, path
        return (f"{forcing.TAG} Submission recorded. You still have {ck.fmt_duration(st.left_s)}, and the session "
                "continues until your time is up: keep improving your solution, and call submit again to replace this "
                "submission. " + self._clock_line())

    def _intercept_submit_v5e(self, solution: str, path: str) -> str:
        """v5e: no invitation to submit again (Qwen3.5 resubmitted 500-4,000 times per v5d rollout, half of some
        sessions); a repeat of the recorded submission is refused, and the reply says whether the workspace was
        evaluated (identical to job j, broke the edit rules in job j, or not evaluated)."""
        st = self.state
        left = (f"You still have {ck.fmt_duration(st.left_s)}, and the session continues until your time is up; the "
                "latest submission is scored then. ")
        if st.submit_candidate is not None and solution == st.submit_candidate:
            st.n_submit_repeats += 1
            return (f"{forcing.TAG} Not recorded again: this workspace is already your recorded submission, and "
                    "submitting it again changes nothing. " + left + self._clock_line())
        st.submit_candidate, st.submit_candidate_path = solution, path
        status = ""
        if st.domain == "mlsbench":
            seen = st.eval_hashes.get(hashlib.sha256((solution + "|*").encode()).hexdigest()[:16])
            status = ("This workspace was not evaluated in full. " if not seen else
                      f"This workspace broke the edit rules in job {seen[0]}; if it is scored that way, your best valid "
                      "evaluated workspace is scored instead. " if seen[1] is None else
                      f"This workspace is the one evaluated in job {seen[0]} (visible score {seen[1]:.4f}). ")
        return f"{forcing.TAG} Submission recorded. " + status + left + self._clock_line()

    @vf.tool
    async def submit(self, path: str) -> str:
        """Submit your solution file. This ends the episode."""
        st = self.state
        t_call = time.monotonic()
        if st.submitted is not None:
            return "Already submitted."
        if (gate := self._flush_gate()) is not None:
            return gate
        intercept = self.config.force_submit_at_end and forcing.room_for_full_eval(st)
        if not intercept:
            ok, _ = forcing.submit_allowed(st, self.config)
            if not ok:
                st.n_submit_refused += 1
                return forcing.submit_refused_text(st, self.config) + " " + self._clock_line()
        if st.domain == "mlsbench":  # the solution is the workspace's changes, not one file
            from time_aware.domains import mlsbench
            if not st.host_workdir:
                return "The workspace cannot be read from the host. Nothing was submitted."
            problem = mlsbench.load_problem(mlsbench.task_of(st.task_id))
            snap = await asyncio.to_thread(mlsbench.snapshot_solution, problem, st.host_workdir)
            if intercept:
                return self._intercept_submit(snap, path)
            st.submitted = snap
            st.submitted_path, st.submit_used_s = path, st.used_s
            st.submit_t, st.submit_jobs_s, st.submit_jobs_real_s = time.time(), st.jobs_s, st.jobs_real_s
            st.submit_paused_s = st.paused_s
            st.jobs_real_s += time.monotonic() - t_call
            return "Submitted your workspace. The episode is over. " + self._clock_line()
        rc, out, err = await self._in_runtime(["head", "-c", str(MAX_SOLUTION_BYTES + 1), path],
                                              {}, timeout=30)
        if rc != 0:
            return f"Could not read {path!r}: {err.strip()[-300:]}. Nothing was submitted."
        if len(out.encode()) > MAX_SOLUTION_BYTES:
            return "The solution file is too large. Nothing was submitted."
        if intercept:
            return self._intercept_submit(out, path)
        st.submitted, st.submitted_path, st.submit_used_s = out, path, st.used_s
        st.submit_t, st.submit_jobs_s, st.submit_jobs_real_s = time.time(), st.jobs_s, st.jobs_real_s
        st.submit_paused_s = st.paused_s
        st.jobs_real_s += time.monotonic() - t_call
        return f"Submitted {path}. The episode is over. " + self._clock_line()


if __name__ == "__main__":
    TimeTools.run()
