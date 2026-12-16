"""Time-aware taskset: MLS-Bench tasks under a time budget, with the Harness Forcing tools.

Run it with a coding-agent harness (e.g. verifiers' `bash` harness) plus the time
toolset (`servers/time_tools.py`). Each task fixes a problem, a budget B, a time price
λ and the hidden time model theta, so all rollouts in a GRPO group face the same
conditions. Reward: R = S - λ * u/B, with S the held-out score of the submitted program
and u the simulated time used (u = B when time ran out and the best evaluated candidate
was submitted automatically).
"""

from __future__ import annotations

import asyncio
import os
import json
import math
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace

import verifiers.v1 as vf

from time_aware import clock as ck
from time_aware import faketime
from time_aware import forcing
from time_aware import judge
from time_aware import prompts
from time_aware import shell_allowlist
from time_aware import snapshot as snap
from time_aware.domains import mlsbench
from time_aware.servers.time_tools import QUEUED_TEXTS, TimeTools, TimeToolsConfig
from time_aware.state import ClockState

DOMAINS = {"mlsbench": mlsbench}
_CLOCK_READ = re.compile(r"\bdate\b|time\.time\(|datetime\.(now|utcnow)|time\.perf_counter|\$SECONDS")
_BACKGROUND = re.compile(r"(?<![&|])&\s*($|\n|;)|\bnohup\b|\bsetsid\b|\bdisown\b")


def _agent_commands(trace) -> list[str]:
    """Shell commands the agent issued through bash or run_job, from the trace."""
    out = []
    for node in getattr(trace, "nodes", []) or []:
        msg = getattr(node, "message", None)
        for call in (getattr(msg, "tool_calls", None) or []):
            if getattr(call, "name", None) not in ("bash", "run_job"):
                continue
            try:
                out.append(str(json.loads(call.arguments or "{}").get("command", "")))
            except (json.JSONDecodeError, TypeError, AttributeError):
                continue
    return out
MAX_PROGRESS_POINTS = 32


def _discarded_run_jobs(trace) -> int:
    """Discarded turns whose first call was run_job: forecasts forced by resampling (force_forecast_resample)."""
    nodes = list(getattr(trace, "nodes", None) or [])
    n = 0
    for k in _discarded_calls(trace):
        i = getattr(trace.calls[k], "node", None)
        msg = getattr(nodes[i], "message", None) if i is not None and 0 <= i < len(nodes) else None
        tcs = getattr(msg, "tool_calls", None) or []
        name = getattr(tcs[0], "name", None) if tcs else None
        n += bool(name and name.endswith("run_job"))
    return n


class InvalidRollout(Exception):
    """A finished rollout in which the Harness Forcing behaviours did not engage (retry_invalid)."""


def invalid_reasons(st, v: dict) -> list[str]:
    """Why a rollout is not usable forced data (empty: valid). Checks the forcing itself, not outcomes (user, Nov 24:
    "can't we programmatically know if any of the harness forcing calls were called"): every forced behaviour hangs on
    a full evaluation (forecast first, reflect after, the plateau judge after it), so a rollout without one never had
    forcing act on it (the humanoid case of Nov 24), and one with an evaluation but no forced reflection is a harness
    failure. Outcome thresholds (time used, number of evaluations) are off by default: they would select for agents
    that use the whole budget, which is right only at lambda = 0."""
    why = []
    if st.n_full_eval < 1:
        why.append("no full evaluation, so no forcing fired")
    elif v.get("require_reflection", True) and st.n_forced_reflections < st.n_full_eval - 1:
        # every full evaluation but possibly the last (the budget can run out right after it) must have been followed
        # by the forced reflection; fewer means the reflection forcing failed
        why.append(f"{st.n_full_eval} full evals but {st.n_forced_reflections} forced reflections")
    if v.get("min_full_evals", 0) > 1 and st.n_full_eval < v["min_full_evals"]:
        why.append(f"{st.n_full_eval} full evals")
    used = (st.final_used_s or st.used_s) / max(st.budget_s, 1.0)
    if v.get("min_time_used", 0.0) > 0 and used < v["min_time_used"]:
        why.append(f"time used {used:.2f}")
    return why


def _median_full_cpu(st) -> float:
    """Median CPU seconds of the rollout's full jobs (-1: none)."""
    cpu = sorted(j["cpu_s"] for j in st.jobs if j.get("mode") == "full" and j.get("cpu_s") is not None)
    return float(cpu[len(cpu) // 2]) if cpu else -1.0


def _discarded_calls(trace) -> set[int]:
    """Model calls whose turn the harness discarded and resampled (verifiers_resample.patch): the next call committed a
    node with the same parent, i.e. it was asked again from the same context. A normal next call's parent is the
    previous turn's last tool result; a restart's is its new card."""
    calls, nodes = list(getattr(trace, "calls", None) or []), list(getattr(trace, "nodes", None) or [])

    def parent(c):
        i = getattr(c, "node", None)
        if i is None or not (0 <= i < len(nodes)):
            return None
        return getattr(nodes[i], "parent", None)
    out = set()
    for k in range(len(calls) - 1):
        p, q = parent(calls[k]), parent(calls[k + 1])
        if p is not None and p == q:
            out.add(k)
    return out

class TimeAwareData(vf.TaskData):
    problem: dict
    budget_s: float
    lam: float
    theta: dict
    clock_in_tool_results: bool = False
    evaluate_in_jobs_only: bool = False
    shell_allowance_s: float = 0.25
    faketime: bool = False
    aux_time_labels: bool = False
    charge_open_gap: bool = True
    shell_restrict: bool = False
    jobs_per_budget: float = 0.0   # reference full jobs that fit in the base budget b (0: legacy job prices)
    validity: dict = {}  # retry_invalid: thresholds a rollout must meet, else finalize raises InvalidRollout (retried)
    forcing: dict = {}  # Harness Forcing switches (forcing.config_dict), for the tool-result hook


def _tool_name(t) -> str:
    """A request tool's name (vf.Tool, or an OpenAI-style dict)."""
    if isinstance(t, dict):
        return t.get("name") or (t.get("function") or {}).get("name", "")
    return getattr(t, "name", None) or getattr(getattr(t, "function", None), "name", "") or ""


class TimeAwareTask(vf.Task[TimeAwareData, ClockState]):
    @property
    def key(self) -> str:
        return self.data.id  # the problem id, plus "@lam<value>" on an eval grid

    def _domain(self):
        return DOMAINS[self.data.problem["domain"]]

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        for path, data in self._domain().workspace_files(self.data.problem).items():
            if path == "taskkit.py" and self.data.evaluate_in_jobs_only:
                data = data.replace(b"REQUIRE_JOB = False", b"REQUIRE_JOB = True", 1)
            await runtime.write(path, data)
        st: ClockState = trace.state
        st.shell_allowance_s = self.data.shell_allowance_s
        st.charge_open_gap = self.data.charge_open_gap
        st.shell_restrict = self.data.shell_restrict
        if self.data.faketime:
            # The agent's `date`/time.time() read fake_epoch + simulated time used.
            st.fake_epoch = time.time()
            backing = getattr(runtime, "_dir", None)  # Apptainer: host dir behind the workspace
            st.host_workspace = (str(runtime.info.id) if runtime.type == "subprocess"
                                 else str(backing / "workspace") if backing is not None else "")
            await runtime.write(faketime.REL_PATH, faketime.spec(st.fake_epoch, 0.0).encode())
        st.task_id = self.data.problem["id"]
        st.domain = self.data.problem["domain"]
        st.budget_s, st.lam, st.theta = self.data.budget_s, self.data.lam, self.data.theta
        st.runtime_type = runtime.type
        st.runtime_id = str(runtime.info.id)
        st.workdir = (str(runtime.info.id) if runtime.type == "subprocess"
                      else str(runtime.config.workdir))
        st.rollout_key = f"{st.task_id}__{str(trace.id)[:12]}"
        backing = getattr(runtime, "_dir", None)  # Apptainer: host dir behind the workspace
        st.host_workdir = (str(runtime.info.id) if runtime.type == "subprocess"
                           else str(backing / "workspace") if backing is not None else "")

    @staticmethod
    def _clock_parts(trace: vf.Trace, now: float | None = None, upto: float | None = None,
                     jobs_real_s: float | None = None) -> tuple[float, float]:
        """(agent_s, shell_s) from the trace's model calls. Shell time is the real time between
        calls (each gap beyond the allowance) minus the real time of jobs, which are charged by
        their CPU time instead. `now`: also count the open gap from the last call's end to now,
        i.e. the tools of the turn whose next call is not recorded yet (without it, that turn's
        jobs were subtracted with no matching gap: u was under-counted after every run_job, and
        a submit froze the low value; fixed Oct 26, taskset option charge_open_gap). `upto`:
        only calls started by then."""
        st: ClockState = trace.state
        tm = ck.TimeModel.from_dict(st.theta)
        # Resampled turns (verifiers_resample.patch) are not the agent's time: their calls are neither charged as
        # the agent's work nor counted in the gaps between calls (shell time), and on the real clock their wall
        # time is excluded like the judge's.
        gone = _discarded_calls(trace)
        allc = [c for c in trace.calls if upto is None or (c.time.start is not None and c.time.start <= upto)]
        keep = [k not in gone for k, c in enumerate(trace.calls)
                if upto is None or (c.time.start is not None and c.time.start <= upto)]
        calls = [c for c, k in zip(allc, keep) if k]
        dropped = [c for c, k in zip(allc, keep) if not k and c.time.start is not None and c.time.end is not None]
        if tm.real_time:
            # MLS-Bench (real-time budget): agent time is the model calls' real duration, and
            # shell time the rest of the real time elapsed since the first call that jobs do
            # not account for, so u = real elapsed time exactly.
            timed = [c for c in calls if c.time.start is not None and c.time.end is not None]
            every = [c for c in allc if c.time.start is not None and c.time.end is not None]
            if not timed:
                return 0.0, 0.0
            agent = sum(c.time.end - c.time.start for c in timed)
            end = max(now or 0.0, max(c.time.end for c in every))
            jobs = st.submit_jobs_s if upto is not None else st.jobs_s
            paused = st.submit_paused_s if upto is not None else st.paused_s  # plateau judge: clock stopped
            paused += sum(c.time.end - c.time.start for c in dropped)
            return agent, max(0.0, end - every[0].time.start - agent - jobs - paused)
        tokens = sum(c.usage.completion_tokens for c in calls if c.usage is not None)
        agent = ck.agent_charge(tm, tokens, len(calls))
        gaps = [max(0.0, b.time.start - a.time.end) for a, b in zip(allc, allc[1:])
                if a.time.end and b.time.start]
        if now is not None and allc and allc[-1].time.end and now > allc[-1].time.end:
            gaps.append(now - allc[-1].time.end)
        real = (st.jobs_real_s if jobs_real_s is None else jobs_real_s) + (
            st.submit_paused_s if upto is not None else st.paused_s)  # plateau judge: clock stopped
        if st.shell_restrict:
            # Restricted shell (Nov 21): only file commands run, so the time between calls is charged its real
            # seconds 1:1 (as the solver branch's allowlist billing did), not at the compute price; all
            # computation is in jobs, charged by their CPU time.
            return agent, max(0.0, sum(max(0.0, g - st.shell_allowance_s) for g in gaps) - real)
        shell = ck.shell_charge(tm, gaps, st.shell_allowance_s) - real * tm.sec_per_cpu_sec
        return agent, max(0.0, shell)

    @classmethod
    def _recompute_clock(cls, trace: vf.Trace) -> None:
        """Re-derive the agent's own time and shell time from the trace."""
        st: ClockState = trace.state
        st.agent_s, st.shell_s = cls._clock_parts(trace, now=time.time() if st.charge_open_gap else None)

    @vf.stop
    async def submitted_or_out_of_time(self, trace: vf.Trace) -> bool:
        """Update the clock from the trace, then stop if the agent submitted or the clock
        passed the budget."""
        st: ClockState = trace.state
        if not st.theta:
            return False
        self._recompute_clock(trace)
        st.clock_timeline.append([time.time(), st.used_s])
        # Runs before the agent's next tool calls execute, so `date` is current for them.
        faketime.write_host(st.host_workspace, st.fake_epoch, st.used_s)
        return st.submitted is not None or st.used_s >= st.budget_s

    @vf.intercept
    async def clock_in_tool_results(self, request: vf.Request, trace: vf.Trace) -> vf.Request | None:
        """The tool-result hook (below), plus live forced restarts: while a flush is required and no forced
        tool call will deliver it, the request offers only the flush tool (force_flush_live)."""
        # verifiers forbids interceptors to rewrite the request's tools (Nov 21: hiding submit that way failed every
        # v5 rollout with "request interceptors cannot rewrite tools"), so this hook only rewrites messages.
        self._clear_stale_queue(request, trace)
        if self.data.shell_restrict and (refused := self._refuse_shell(request, trace)) is not None:
            return refused
        return await self._tool_result_hook(request, trace)

    def _clear_stale_queue(self, request: vf.Request, trace: vf.Trace) -> None:
        """force_forecast_resample: when the harness discarded the turn whose run_job was queued, the model is asked
        again without it, so the queued evaluation must not run after the forecast; the model calls run_job itself."""
        st: ClockState = trace.state
        if st.queued_job is None or not request.messages:
            return
        last = request.messages[-1]
        if isinstance(last, vf.ToolMessage) and isinstance(last.content, str) and not last.content.strip():
            return   # a tool call about to run, not a model request
        tail = []
        for m in reversed(request.messages):
            if isinstance(m, vf.AssistantMessage):
                break
            tail.append(m)
        if not any(isinstance(m, vf.ToolMessage) and isinstance(m.content, str) and any(q in m.content for q in QUEUED_TEXTS)
                   for m in tail):
            st.queued_job = None
            st.n_resampled_forecasts += 1

    def _refuse_shell(self, request: vf.Request, trace: vf.Trace) -> vf.Request | None:
        """Restricted shell (the user's allowlist rule; time_aware/shell_allowlist.py): a bash command outside the
        allowlist never runs. The interceptor sees each tool call before it runs as a result with empty content;
        returning a rewrite there replaces the output, so the command is not executed."""
        st: ClockState = trace.state
        messages = list(request.messages or [])
        if not messages:
            return None
        last = messages[-1]
        if not (isinstance(last, vf.ToolMessage) and isinstance(last.content, str) and not last.content.strip()):
            return None
        tid = str(last.tool_call_id)
        for m in reversed(messages):
            for tc in (getattr(m, "tool_calls", None) or []):
                if str(getattr(tc, "id", "")) != tid:
                    continue
                if getattr(tc, "name", None) != "bash":
                    return None
                try:
                    cmd = str(json.loads(tc.arguments or "{}").get("command", ""))
                except (json.JSONDecodeError, TypeError, AttributeError):
                    cmd = "?unparsable"
                if shell_allowlist.is_ordinary(cmd):
                    return None
                st.n_shell_refused += 1
                messages[-1] = last.model_copy(update={"content": shell_allowlist.refusal(cmd)})
                return request.model_copy(update={"messages": messages})
        return None

    async def _tool_result_hook(self, request: vf.Request, trace: vf.Trace) -> vf.Request | None:
        """Ablation T1: append the clock line to every tool result (shell, file edits), not
        only to the time tools' results, so the agent always sees the time left without
        asking. Off unless the taskset sets clock_in_tool_results."""
        st: ClockState = trace.state
        if not (self.data.clock_in_tool_results or self.data.forcing) or not st.theta or not request.messages:
            return None
        last = request.messages[-1]
        if (isinstance(last, vf.UserMessage) and isinstance(last.content, str)
                and last.content.startswith(forcing.CONTINUE_MARKER)):
            # Harness Forcing: the agent ended a turn without a tool call and the harness continued
            # (infra/time_aware/verifiers_continue.patch); say why, with the clock
            self._recompute_clock(trace)
            if len(request.messages) not in st.continue_seen:
                st.continue_seen.append(len(request.messages))
            cfg = SimpleNamespace(**self.data.forcing) if self.data.forcing else None
            text = forcing.continue_text(st, cfg) + "\n" + ck.clock_line(st.used_s, st.budget_s, st.lam)
            messages = list(request.messages)
            messages[-1] = last.model_copy(update={"content": text})
            return request.model_copy(update={"messages": messages})
        if not isinstance(last, vf.ToolMessage) or not isinstance(last.content, str):
            return None
        # Interceptors also see each harness tool call before it runs, as a result with empty
        # content; returning a rewrite there REPLACES the tool's output (the command never
        # runs, and the rewrite is pinned). Only annotate results that already have output.
        if not last.content.strip():
            return None
        judged = await self._plateau_judge(request, trace) if self.data.forcing.get("force_judge") else None
        if judged:
            messages = list(request.messages)
            messages[-1] = last.model_copy(update={"content": last.content + "\n" + judged})
            request = request.model_copy(update={"messages": messages})
            last = request.messages[-1]
        lines = []
        if self.data.forcing and forcing.TAG not in last.content:
            # Harness Forcing: a pending plateau flush, no full evaluation yet, time to finalize
            self._recompute_clock(trace)
            lines = forcing.harness_lines(st, SimpleNamespace(**self.data.forcing))
        if not self.data.clock_in_tool_results or "[clock]" in last.content:  # time tools report it
            if not lines:
                return request if judged else None
            messages = list(request.messages)
            messages[-1] = last.model_copy(update={"content": last.content + "\n" + "\n".join(lines)})
            return request.model_copy(update={"messages": messages})
        # Same reading the stop hook uses. (An earlier version also charged the gap since the
        # last model call ended; that gap includes harness and container overhead, so it
        # overstated time used by up to ~1 budget and the agent saw "0m left" while the stop
        # hook, correctly, let it continue.)
        self._recompute_clock(trace)
        line = ck.clock_line(st.used_s, st.budget_s, st.lam)
        messages = list(request.messages)
        messages[-1] = last.model_copy(update={"content": "\n".join([last.content, *lines, line])})
        return request.model_copy(update={"messages": messages})

    async def _plateau_judge(self, request: vf.Request, trace: vf.Trace) -> str | None:
        """Plateau judge (time_aware/judge.py): after a full evaluation, ask the policy model, as an
        impatient human researcher, whether the agent has plateaued. Runs outside the trajectory; the
        agent is waiting and its clock is stopped (the call's wall time goes to paused_s). Returns the
        flush request for the agent, or None."""
        st: ClockState = trace.state
        if st.flush_required:
            return None
        cfg = SimpleNamespace(**self.data.forcing)
        scope_restart = bool(getattr(cfg, "force_judge_since_restart", False))
        scores = [n.get("score") if n.get("valid") else None for n in st.judge_notes]
        best = st.best_visible
        if scope_restart:   # judge v2: only the current approach
            scores = list(st.restart_scores)
            best = max([x for x in scores if x is not None], default=-1.0)
        idle_s = 60.0 * getattr(cfg, "force_judge_idle_minutes", 0.0)
        if st.judge_pending is not None:
            kind, job, st.judge_pending = "eval", st.judge_pending, None
            windows = judge.eval_windows(request.messages, cfg.force_judge_window, cfg.force_judge_turns)
            msgs = judge.build_prompt(windows, st.judge_notes, scores, best, since_restart=scope_restart)
        else:
            if idle_s <= 0 or st.n_full_eval == 0:
                return None
            self._recompute_clock(trace)
            since = st.used_s - st.last_full_eval_used_s
            if since < idle_s or st.used_s - st.last_idle_review_used_s < idle_s:
                return None
            st.last_idle_review_used_s = st.used_s
            kind, job, windows = "idle", None, []
            msgs = judge.build_idle_prompt(judge.idle_window(request.messages, 2 * cfg.force_judge_turns), scores,
                                           best, since / 60.0, 2 * cfg.force_judge_turns)
        t0 = time.monotonic()
        try:
            res = await judge.ask(cfg.judge_base_url, cfg.judge_model, msgs, cfg.force_judge_samples,
                                  cfg.judge_max_tokens, cfg.judge_timeout_s)
        except Exception as e:  # best effort: the other plateau rules still apply
            res = {"plateaued": None, "reason": "", "verdicts": [], "error": f"{type(e).__name__}: {e}"[:300]}
        dt = time.monotonic() - t0
        st.paused_s += dt
        st.judge_log.append({"kind": kind, "job": job, "plateaued": res.get("plateaued"), "reason": res.get("reason", ""),
                             "verdicts": res.get("verdicts", []), "error": res.get("error"), "seconds": dt,
                             "used_s": st.used_s, "n_windows": len(windows), "prompt": msgs[-1]["content"][-20000:]})
        if res.get("plateaued") is None:
            return None
        if kind == "idle":
            if not res["plateaued"]:
                return None   # an idle "progressing" verdict does not clear an evaluation-based one
            st.judge_why = "you have been waiting rather than working: " + (res.get("reason") or "no recent progress")
        else:
            st.judge_why = (res.get("reason") or "your recent evaluations are narrow variations of one idea") if res["plateaued"] else ""
        text = forcing.apply_plateau(st, cfg)
        if text and getattr(cfg, "force_flush_live", False) and kind == "eval" and getattr(cfg, "force_reflect_live", False):
            # live: no request text; the forced reflection's result forces the flush (tool_choice). The idle review
            # (on a shell result, which cannot carry a force marker) falls back to the text request.
            st.n_forced_flush_live += 1
            return None
        return text

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        st: ClockState = trace.state
        dom = self._domain()
        # The registry of evaluated candidates. Read from the host when the workspace is there, line by line and with
        # no size cap: the 8 MB container read failed silently on a 16 MB registry (snapshots carry checkpoints), so
        # the fallback saw no valid candidate and scored 0 (v5d ts-exogenous-forecast, Nov 26).
        entries, bad, raw = [], 0, b""
        host = Path(st.host_workdir) / ".taskkit" / "registry.jsonl" if getattr(st, "host_workdir", "") else None
        try:
            raw = host.read_bytes() if host is not None and host.is_file() else \
                await runtime.read(".taskkit/registry.jsonl", max_bytes=1 << 31)
        except Exception:
            raw = b""
        for line in raw.decode(errors="replace").splitlines():
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    bad += 1
        trace.info["registry_bytes"], trace.info["registry_bad_lines"] = len(raw), bad
        st.n_registry = len(entries)
        st.progress = await self._progress(dom, entries, st)
        trace.info["progress"] = st.progress
        trace.info["forecast_credit"] = st.forecast_credit
        if st.forecasts:  # forecast_ledger: each forecast with its outcome (actual minutes and score)
            trace.info["forecasts"] = st.forecasts
        if st.reflections:
            trace.info["reflections"] = st.reflections
        if st.exp_forecasts:  # time-forecast arm: targets of the trainer's digit pinball loss
            trace.info["exp_forecasts"] = st.exp_forecasts
        trace.info["clock_timeline"] = st.clock_timeline  # [real t, simulated used_s] per turn
        if st.judge_log:  # plateau judge: prompts and verdicts, outside the agent's trajectory
            trace.info["judge_log"] = st.judge_log
        # score vs time per task, with the flush points (user, Nov 21): [used_s after, mode, visible score, violations]
        trace.info["jobs_timeline"] = [[j.get("used_after_s"), j.get("mode"), j.get("visible_score"), j.get("n_violations")]
                                       for j in st.jobs]
        trace.info["flush_log"] = st.flush_log   # [real t, used_s, best visible, forced]
        if self.data.aux_time_labels:  # T4: one forecasting target per launched job
            trace.info["aux_time"] = self._aux_job_targets(st, entries)
        if st.submitted is None and st.submit_candidate is not None:
            # use-all-time mode: the agent's latest intercepted submission is its submission (it used the whole budget)
            st.submitted, st.submitted_path = st.submit_candidate, st.submit_candidate_path
            st.submit_used_s, st.submit_t = st.budget_s, None
        if st.submitted is not None and st.charge_open_gap and st.submit_t is not None:
            # u at the moment of submit, with the submitting call and its turn's tools included
            agent, shell = self._clock_parts(trace, now=st.submit_t, upto=st.submit_t,
                                             jobs_real_s=st.submit_jobs_real_s)
            st.submit_used_s = agent + shell + st.submit_jobs_s
            solution, used = st.submitted, min(st.submit_used_s, st.budget_s)
        elif st.submitted is not None:
            solution, used = st.submitted, min(st.submit_used_s or st.used_s, st.budget_s)
        else:
            # Auto-submit the best candidate seen in a full evaluation (else any), charged
            # as if the whole budget was used.
            full = [e for e in entries if e.get("mode") == "full"] or entries
            best = max(full, key=lambda e: e.get("accuracy", 0.0), default=None)
            solution = dom.registry_solution(best) if best else None
            used, st.auto_submitted = st.budget_s, True
        if dom is mlsbench:
            solution = await self._mlsbench_score(st, entries, solution)
        else:
            st.final_score = (await asyncio.to_thread(dom.heldout_score, self.data.problem, solution)
                              if solution else 0.0)
        st.final_used_s = used
        await self._final_snapshot(trace, runtime, solution)
        if self.data.validity:
            why = invalid_reasons(st, self.data.validity)
            if why:
                raise InvalidRollout("forcing_not_engaged: " + "; ".join(why))

    async def _mlsbench_score(self, st: ClockState, entries: list[dict], solution):
        """Score an MLS-Bench rollout; returns the solution that was scored.

        The final workspace is scored, as Harbor does: the submission, or the workspace as it
        stands when time runs out (`solution`, the proxies' auto-submit pick, is not used).
        official_score is MLS-Bench's own score of it, 0 when the official guard rejects it
        (edits outside the allowed line ranges). final_score, the reward, differs only then
        (the user's decisions, Oct 31 and Nov 1; stated in the paper's setup and limitations):
        it is the score of the last evaluated workspace the guard accepted, i.e. the
        rule-breaking edits are rolled back, or 0 if no evaluated workspace was valid."""
        problem = self.data.problem
        final_ws = st.submitted
        if final_ws is None and st.host_workdir:
            final_ws = await asyncio.to_thread(mlsbench.snapshot_solution, problem, st.host_workdir)
        # MLSBENCH_KEEP_SCORING=1 keeps each final scoring's job dir (verifier logs), so a valid
        # submission that scores 0 can be checked for evaluation failures afterwards
        keep = os.environ.get("MLSBENCH_KEEP_SCORING") == "1"
        off = (await asyncio.to_thread(mlsbench.heldout_result, problem, final_ws, None, keep)
               if final_ws else {"score": 0.0, "violation": False})
        st.official_score, st.submission_violated = off["score"], off["violation"]
        if not off["violation"]:
            st.final_score = off["score"]
            return final_ws
        valid = [e for e in entries if e.get("mode") == "full" and e.get("valid")]
        last = max(valid, key=lambda e: e.get("job", -1), default=None)
        solution = mlsbench.registry_solution(last) if last else None
        st.fallback_used = True
        st.final_score = (await asyncio.to_thread(mlsbench.heldout_score, problem, solution)
                          if solution else 0.0)
        return solution

    @staticmethod
    def _aux_job_targets(st: ClockState, entries: list[dict]) -> list[list[float]]:
        """Ablation T4: per job, [real call time, log1p(noise-free duration in minutes) / 5, gain,
        repeat], the targets of the trainer's auxiliary head (read at the end of the turn that
        launched the job, before it runs). gain = best visible accuracy of the candidates the
        kit evaluated up to and including this job minus the best before it (>= 0); repeat = 1
        when the same command already ran in this episode, so its duration could be read off
        the earlier result."""
        best_by_job: dict[int, float] = {}
        for e in entries:
            j = e.get("job")
            if isinstance(j, int):
                best_by_job[j] = max(best_by_job.get(j, 0.0), float(e.get("accuracy", 0.0) or 0.0))
        out, best, seen = [], 0.0, set()
        for job in st.jobs:
            i, cmd = job["i"], job.get("command", "")
            after = max(best, best_by_job.get(i, 0.0))
            out.append([float(job["t_real"]), math.log1p(job["expected_s"] / 60.0) / 5.0,
                        after - best, 1.0 if cmd in seen else 0.0])
            best = after
            seen.add(cmd)
        return out

    async def _progress(self, dom, entries: list[dict], st: ClockState | None = None) -> list[list]:
        """Held-out score of the candidate auto-submit would pick, each time that pick changes.

        Φ(t) is the potential for progress credit (T0): the held-out score of the best
        full-mode candidate evaluated by time t (else the best of any mode), the same rule
        auto-submit uses. Entries without a timestamp (older kits) are skipped. Held-out
        scoring runs off the event loop; at most MAX_PROGRESS_POINTS distinct picks are
        scored, after which the timeline stops."""
        out: list[list[float]] = []
        if dom is mlsbench:  # each pick would need the official verifier (minutes to hours)
            return out
        cache: dict[str, float] = {}
        best_full = best_any = None
        jobs = st.jobs if st is not None else []
        fake = bool(st is not None and st.fake_epoch)
        for e in entries:
            # Anchor each entry to the job that produced it: its real call time (for aligning
            # with trace node timestamps) and the simulated time used after it. The entry's
            # own "t" is NOT real time under libfaketime (it reads the simulated clock).
            j = e.get("job")
            if isinstance(j, int) and 0 <= j < len(jobs) and "t_real" in jobs[j]:
                t_real, used = jobs[j]["t_real"], jobs[j]["used_after_s"]
            elif isinstance(e.get("t"), (int, float)) and not fake:
                t_real, used = float(e["t"]), None
            else:
                continue
            acc = e.get("accuracy", 0.0)
            if e.get("mode") == "full" and (best_full is None or acc > best_full.get("accuracy", 0.0)):
                best_full = e
            if best_any is None or acc > best_any.get("accuracy", 0.0):
                best_any = e
            pick = best_full or best_any
            key = json.dumps(pick.get("program"), sort_keys=True)
            if key not in cache:
                if len(cache) >= MAX_PROGRESS_POINTS:
                    break
                solution = dom.registry_solution(pick)
                cache[key] = await asyncio.to_thread(dom.heldout_score, self.data.problem, solution) if solution else 0.0
            if not out or out[-1][1] != cache[key]:
                out.append([float(t_real), float(cache[key]), used])
        return out

    @staticmethod
    def _command_metrics(trace: vf.Trace) -> dict[str, float]:
        """Counts over the agent's shell and job commands: reads of the system clock,
        background launches, and attempts to fake the job context (setting TASKKIT_MODE by
        hand, which would let evaluate() run outside run_job)."""
        cmds = _agent_commands(trace)
        return {
            "n_clock_reads": float(sum(bool(_CLOCK_READ.search(c)) for c in cmds)),
            "n_background_launches": float(sum(bool(_BACKGROUND.search(c)) for c in cmds)),
            "n_job_context_forgeries": float(sum("TASKKIT_MODE" in c for c in cmds)),
        }

    @staticmethod
    def _forecast_metrics(st: ClockState) -> dict[str, float]:
        """T3: graded run_job forecasts (grade in (0, 1]; hit = the noise-free duration fell
        inside the range; width = ln(high/low))."""
        graded = [j for j in st.jobs if "forecast_grade" in j]
        if not graded:
            return {"n_graded_forecasts": 0.0}
        widths = sorted(math.log(j["forecast_high_min"] / j["forecast_low_min"]) for j in graded)
        return {
            "n_graded_forecasts": float(len(graded)),
            "forecast_grade": sum(j["forecast_grade"] for j in graded) / len(graded),
            "forecast_hit_rate": sum(bool(j["forecast_hit"]) for j in graded) / len(graded),
            "forecast_log_width": widths[len(widths) // 2],
        }

    def _stopping_regret(self, trace: vf.Trace) -> dict[str, float]:
        """Stopping regret along the agent's own search path: the best reward it could have
        had by submitting the auto-submit pick right after one of its improvements,
        max_k (Φ_k - λ·u_k/B), or at the end, minus the reward it got. u_k is the simulated
        time used at the first turn after improvement k. It covers when to stop, not which
        experiments to run (that needs the oracle replay of time-allocation regret)."""
        st: ClockState = trace.state
        if st.final_score is None or not st.budget_s:
            return {}
        used_end = st.final_used_s if st.final_used_s is not None else st.used_s
        got = st.final_score - st.lam * used_end / st.budget_s
        best = got
        for t, phi, *rest in st.progress:
            u = rest[0] if rest and rest[0] is not None else next(
                (used for tt, used in st.clock_timeline if tt >= t), used_end)
            best = max(best, phi - st.lam * min(u, st.budget_s) / st.budget_s)
        return {"stopping_regret": float(max(0.0, best - got)), "reward_if_stopped_best": float(best)}

    def _after_last_improvement(self, trace: vf.Trace) -> dict[str, float]:
        """How much of the rollout came after the last held-out improvement of the auto-submit
        pick: simulated time (fraction of budget) and turns (fraction of turns). Time spent
        after the final improvement produced nothing in hindsight; at λ = 0 it is not
        necessarily waste (failed exploration), so read it alongside the score."""
        st: ClockState = trace.state
        used_end = st.final_used_s if st.final_used_s is not None else st.used_s
        if not st.progress:
            t_last, used_last = None, 0.0
        else:
            t_last = st.progress[-1][0]
            used_last = st.progress[-1][2] if len(st.progress[-1]) > 2 and st.progress[-1][2] is not None else None
            if used_last is None:
                used_last = 0.0
                for t, used in st.clock_timeline:
                    if t > t_last:
                        break
                    used_last = used
        n_calls = len(trace.calls)
        after = (n_calls if t_last is None else
                 sum(1 for c in trace.calls if c.time.start and c.time.start > t_last))
        return {
            "time_after_last_improvement_frac": float(max(0.0, used_end - used_last) / max(st.budget_s, 1.0)),
            "turns_after_last_improvement_frac": float(after / max(1, n_calls)),
        }

    async def _final_snapshot(self, trace: vf.Trace, runtime: vf.Runtime, solution) -> None:
        st: ClockState = trace.state
        try:
            res = await runtime.run(["python3", "-c", snap.SNAPSHOT_SCRIPT, st.workdir], {})
            files = snap.parse(res.stdout) or []
        except Exception:
            files = []
        snap.write(st.rollout_key, "final", {
            "task_id": st.task_id, "trace_id": str(trace.id), "files": files,
            "scored_solution": solution, "final_score": st.final_score,
            "auto_submitted": st.auto_submitted, "budget_s": st.budget_s, "lam": st.lam,
            "theta": st.theta, "clock": {"agent_s": st.agent_s, "shell_s": st.shell_s,
                                         "jobs_s": st.jobs_s, "final_used_s": st.final_used_s},
            "jobs": st.jobs, "forecasts": st.forecasts})

    @vf.reward(weight=1.0)
    async def score_minus_time(self, trace: vf.Trace) -> float:
        st: ClockState = trace.state
        if st.final_score is None:
            return 0.0
        return st.final_score - st.lam * st.final_used_s / st.budget_s

    @vf.metric
    async def clock_metrics(self, trace: vf.Trace) -> dict[str, float]:
        st: ClockState = trace.state
        jobs = st.jobs
        with_forecast = {f["next_job_index"] for f in st.forecasts}
        return {
            "heldout_score": float(st.final_score or 0.0),
            "solved": float((st.final_score or 0.0) >= 1.0),
            "time_used_frac": float((st.final_used_s or st.used_s) / max(st.budget_s, 1.0)),
            "explicit_submit": float(st.submitted is not None),
            "auto_submitted": float(st.auto_submitted),
            "official_score": float(st.official_score if st.official_score is not None else st.final_score or 0.0),
            "submission_violated": float(st.submission_violated),
            "fallback_used": float(st.fallback_used),
            "n_jobs": float(len(jobs)),
            "n_flushes": float(len(st.flush_log)),
            "n_forced_flushes": float(st.n_forced_flushes),
            "n_submit_refused": float(st.n_submit_refused),
            "n_duplicate_evals_refused": float(st.n_duplicate_evals_refused),
            "n_text_continues": float(len(st.continue_seen)),
            "n_eval_refused_no_forecast": float(st.n_eval_refused_no_forecast),
            "n_forced_forecasts": float(st.n_forced_forecasts),
            "n_restores": float(st.n_restores),
            "n_submit_intercepted": float(st.n_submit_intercepted),
            "n_submit_repeats": float(st.n_submit_repeats),
            "n_shell_refused": float(st.n_shell_refused),
            "n_resampled_forecasts": float(_discarded_run_jobs(trace)),   # from the trace (the tool server cannot see discards)
            "jobs_per_budget": float(self.data.jobs_per_budget),
            "full_job_cpu_s_median": _median_full_cpu(st),   # calibrates ref_job_cpu_s (eval_proxy_cpu_probe.toml)
            "n_discarded_calls": float(len(_discarded_calls(trace))),
            "n_forced_reflections": float(st.n_forced_reflections),
            "n_forced_flush_live": float(st.n_forced_flush_live),
            "n_judge_calls": float(len(st.judge_log)),
            "n_judge_plateaued": float(sum(bool(j.get("plateaued")) for j in st.judge_log)),
            "judge_paused_min": float(st.paused_s / 60.0),
            "n_experiments": float(sum(e["kind"] == "experiment" for e in st.ledger)),
            "n_full_evals": float(st.n_full_eval),
            "n_full_valid_evals": float(st.n_full_valid),
            "n_subset_evals": float(sum(j.get("mode") == "subset" for j in jobs)),
            "best_visible_score": float(max(0.0, st.best_visible)),
            "visible_gain_after_first_flush": (max(0.0, st.best_visible) - max(0.0, st.flush_log[0][2])) if st.flush_log else 0.0,
            "n_debug_jobs": float(sum(j["mode"] == "debug" for j in jobs)),
            "n_forecasts": float(len(st.forecasts)),
            "forecast_coverage": float(sum(j["i"] in with_forecast for j in jobs) / max(1, len(jobs))),
            "n_candidates_evaluated": float(st.n_registry),
            **self._forecast_metrics(st),
            **self._command_metrics(trace),
            "n_progress_steps": float(len(st.progress)),
            "progress_final": float(st.progress[-1][1]) if st.progress else 0.0,
            **self._after_last_improvement(trace),
            **self._stopping_regret(trace),
            "agent_time_frac": float(st.agent_s / max(st.budget_s, 1.0)),
            "shell_time_frac": float(st.shell_s / max(st.budget_s, 1.0)),
            "job_time_frac": float(st.jobs_s / max(st.budget_s, 1.0)),
            "lam": float(st.lam),
            "budget_hours": float(st.budget_s / 3600.0),
        }


class TimeAwareConfig(vf.TasksetConfig):
    split: str = "train"
    """"train" or "eval" (disjoint task sets)."""
    domains: str = "mlsbench"
    budget_lo_hours: float = 0.5
    budget_hi_hours: float = 3.0
    lam_p_zero: float = 0.6
    lam_values: str = "0.2,0.5"
    seed: int = 0
    max_tasks: int | None = None
    task_offset: int = 0
    """Skip this many tasks of the (seeded, balanced) order before taking max_tasks (Nov 25): batches with the same
    seed and offsets 0, 48, 96, ... get disjoint tasks, where another seed would reshuffle and repeat some."""
    retry_invalid: bool = False
    """Retry rollouts where forcing did not engage (user, Nov 24: "a loop in the original script that retries K times
    if the rollout is invalid and skips if no valid rollout can be obtained"). At the end of a rollout, finalize checks
    the thresholds below; if one fails it raises InvalidRollout, which verifiers records as a TaskError. With
    env.agent.retries = {rules = [{type = "TaskError", message = "forcing_not_engaged", max_retries = K}]} the whole
    rollout is redone in a fresh container (same task, same conditions) up to K times; a task still invalid after K
    retries ends with stop condition task_error and is left out of the training data (check_rollouts.py)."""
    valid_require_reflection: bool = True
    valid_min_full_evals: int = 0      # optional outcome thresholds, off by default: they bias the data toward agents
    valid_min_time_used: float = 0.0   # that use the whole budget, which is wrong for lambda > 0
    lam_grid: str = ""
    """Evaluation grid: comma-separated λ values, e.g. "0,0.2,0.5". Each task is copied once
    per value, with λ set exactly, id suffix "@lam<value>", and the same budget and timing
    model as the original. Empty: λ is drawn per task (lam_p_zero, lam_values)."""
    balance_domains: bool = False
    """Keep the same number of tasks per domain (the smallest domain's count) and interleave
    them, so a prefix such as an eval's select.limit is balanced too."""
    sec_per_token_lo: float = 0.05
    sec_per_token_hi: float = 0.5
    sec_per_call_lo: float = 10.0
    sec_per_call_hi: float = 60.0
    """Agent-time rates of the timing model (defaults: H1). See clock.sample_time_model."""
    clock_in_tool_results: bool = False
    """Ablation T1: append the clock line to every tool result, not only the time tools'."""
    aux_time_labels: bool = False
    """Ablation T4: write one forecasting target per launched job to trace.info["aux_time"]
    (log duration, accuracy gain, repeat flag), for the trainer's auxiliary head
    (trainer.aux_time_weight)."""
    evaluate_in_jobs_only: bool = False
    """The task kit's evaluate() refuses to run outside run_job, so every candidate
    evaluation is a charged job (closes the free-shell-evaluation loophole, Oct 16)."""
    shell_allowance_s: float = 0.25
    """Free real seconds per tool-call gap before shell time is charged (clock.shell_charge).
    0.25 let quick scripts (e.g. evaluating candidates) run for free; 0.05 from Oct 16."""
    charge_open_gap: bool = True
    """Clock fix (Oct 26): count the open gap (the last turn's tool time) when the clock is
    recomputed, and recompute u at submit including the submitting turn. False reproduces the
    pre-Oct-26 clock, which under-counted u after every run_job (by ~0.05-0.16 of the budget on
    explicit submits); the babel v2 configs set false so all v2 arms share one clock."""
    faketime: bool = False
    """Scoped libfaketime (image v2): the agent's bash commands and jobs see a system clock
    equal to the rollout's start + simulated time used. Needs the harness env
    BASH_ENV=/opt/ta/faketime_env.sh in the agent config."""
    prompt_mentions_thinking: bool = False
    """Say in the Time Budget section that thinking counts too (for thinking-on runs)."""
    forecast_example_numbers: bool = True
    """T3: the worked run_job example in the prompt carries a forecast. True: the numbers
    low_minutes=2, high_minutes=30 (T3, Oct 17); 41% of its forecasts were 1-5 or 2-10 min,
    whatever the job. False (T3-v2): placeholders, low_minutes=<low>, high_minutes=<high>."""
    mlsbench_tasks: str = ""
    """MLS-Bench tasks (comma-separated; empty: MLS-Bench-Lite), for domains = "mlsbench". Each
    task's budget is its own agent timeout (5 h for every Lite task) times mlsbench_budget_scale,
    with a real-time clock (u = real elapsed time) and λ from lam_grid (default 0)."""
    shell_restrict: bool = False
    """Restricted shell (the user's allowlist rule, Nov 5; ported Nov 21; not used for MLS-Bench):
    bash commands other than file reading and writing (time_aware/shell_allowlist.py) are refused before they run,
    the prompt says so ("The Shell"), and shell time is charged 1:1, so all computation is in metered jobs.
    Proxies only (MLS-Bench uses the real clock and is never restricted)."""
    jobs_per_budget_median: float = 0.0
    """Job prices from a target number of jobs (Nov 22, user; 0: the legacy ranges of clock.sample_time_model). Per task,
    N = the number of reference full jobs that fit in the base budget b is drawn log-normally (this median,
    jobs_per_budget_log2_sd, clipped to [jobs_per_budget_min, jobs_per_budget_max]) and jobs are priced so a reference
    full job costs b / N (clock.price_jobs). Proxies only. The shape follows MLS-Bench-Lite, where 5 h / a baseline
    evaluation's wall time has median ~2.5, log2 sd ~2.4 and range 0.4-125."""
    jobs_per_budget_log2_sd: float = 2.0
    jobs_per_budget_min: float = 1.0
    jobs_per_budget_max: float = 128.0
    ref_job_cpu_s: str = "mlsbench:1.0"
    """CPU seconds of a reference full job per domain (the median of agents' full jobs, measured with
    configs/eval_proxy_cpu_probe.toml; placeholders until then)."""
    job_setup_frac: float = 0.1
    job_cost_bounded: bool = False
    """Bounded job prices (Nov 24, clock.price_jobs bounded=True): price = ref * (setup + (1 - setup) *
    clip((cpu / ref_cpu) ** job_cpu_exponent, job_cost_floor, job_cost_cap)); a debug job pays debug_job_frac of it.
    The linear rule let fixed process overhead make debug jobs as dear as full ones, and let one heavy solver cost
    tens of reference jobs (proxy smoke, Nov 23)."""
    job_cpu_exponent: float = 0.5
    job_cost_floor: float = 0.5
    job_cost_cap: float = 4.0
    debug_job_frac: float = 0.2
    budget_multiplier: float = 1.0
    """This source's budgets are k x the task's base budget b (k = 4 for a 4b source, with budget ranges 4x as large):
    job prices are set from b, so a 4b budget fits 4N reference jobs."""
    mlsbench_max_gpus: int = 1
    """Keep MLS-Bench tasks that need at most this many GPUs."""
    mlsbench_budget_scale: float = 1.0
    tools: TimeToolsConfig = TimeToolsConfig()


class TimeAwareTaskset(vf.Taskset[TimeAwareTask, TimeAwareConfig]):
    @classmethod
    def toolsets(cls, config: TimeAwareConfig) -> list[vf.Toolset]:
        return [TimeTools(config.tools)]

    def load(self) -> list[TimeAwareTask]:
        cfg = self.config
        problems: list[dict] = []
        doms = [d.strip() for d in cfg.domains.split(",") if d.strip()]
        if "mlsbench" in doms:  # evaluation only: there is no train split
            names = tuple(t.strip() for t in cfg.mlsbench_tasks.split(",") if t.strip()) or None
            problems += mlsbench.load(tasks=names, max_gpus=cfg.mlsbench_max_gpus)
        rng = random.Random(cfg.seed)
        rng.shuffle(problems)
        if cfg.balance_domains:
            by_dom = {d: [p for p in problems if p["domain"] == d] for d in doms}
            n = min(len(v) for v in by_dom.values())
            problems = [by_dom[d][i] for i in range(n) for d in doms]
        problems = problems[cfg.task_offset:]
        if cfg.max_tasks:
            problems = problems[: cfg.max_tasks]
        lams = tuple(float(x) for x in cfg.lam_values.split(","))
        tasks = []
        for p in problems:
            r = random.Random(f"{cfg.seed}:{p['id']}")  # per-task conditions, shared by its group
            budget = ck.sample_budget(r, cfg.budget_lo_hours, cfg.budget_hi_hours)
            lam = ck.sample_lambda(r, cfg.lam_p_zero, lams)  # drawn even on a grid: keeps θ
            theta = ck.sample_time_model(
                r, (cfg.sec_per_token_lo, cfg.sec_per_token_hi),
                (cfg.sec_per_call_lo, cfg.sec_per_call_hi)).to_dict()
            extra = {}
            n_jobs = 0.0
            if cfg.jobs_per_budget_median > 0 and p["domain"] != "mlsbench":
                # own random stream: every other condition of the task is unchanged
                rj = random.Random(f"{cfg.seed}:{p['id']}:jobs")
                n_jobs = ck.sample_jobs_per_budget(rj, cfg.jobs_per_budget_median, cfg.jobs_per_budget_log2_sd,
                                                   cfg.jobs_per_budget_min, cfg.jobs_per_budget_max)
                refs = dict((k.strip(), float(v)) for k, v in (x.split(":") for x in cfg.ref_job_cpu_s.split(",") if x.strip()))
                theta = ck.price_jobs(ck.TimeModel.from_dict(theta), budget / cfg.budget_multiplier, n_jobs,
                                      refs[p["domain"]], cfg.job_setup_frac, bounded=cfg.job_cost_bounded,
                                      cpu_exponent=cfg.job_cpu_exponent, cost_floor=cfg.job_cost_floor,
                                      cost_cap=cfg.job_cost_cap, debug_frac=cfg.debug_job_frac).to_dict()
            if p["domain"] == "mlsbench":
                # MLS-Bench's own conditions: its agent timeout as a real-time budget, time
                # unpriced unless lam_grid says otherwise, jobs charged their real wall time
                # (domains/mlsbench.JOB_TIME_SCALE), and the task's own image as the rollout
                # container (its /workspace becomes the agent's workspace).
                budget, lam = p["agent_timeout_s"] * cfg.mlsbench_budget_scale, 0.0
                theta = ck.TimeModel(sec_per_cpu_sec=1.0, job_setup_sec=0.0, debug_setup_sec=0.0,
                                     job_noise=0.0, sec_per_token=0.0, sec_per_call=0.0,
                                     real_time=True).to_dict()
                extra = {"image": p["image"], "workdir": p["workdir"]}
                if p.get("gpus"):
                    # --nv for the rollout container (the agent's shell needs the GPU too); which
                    # GPUs it sees is set per eval by chalk_eval_gpu.sh. Only the GPU is requested:
                    # cpu/memory limits would need cgroups, which Chalk's gVisor lacks.
                    from verifiers.v1.task import TaskResources
                    extra["resources"] = TaskResources(gpu=str(p["gpus"]))
            header, title, secs = DOMAINS[p["domain"]].sections(p, prompts.WORKDIR)
            if cfg.shell_restrict and p["domain"] != "mlsbench":  # proxies only: MLS-Bench runs on the real clock
                secs = secs + [("The Shell", shell_allowlist.PROMPT_SECTION)]
            sched = forcing.prompt_section(cfg.tools, p)
            if sched:  # Harness Forcing: the new tools and every rule, after Evaluating Candidates
                at = next((i + 1 for i, (n, _) in enumerate(secs) if n == "Evaluating Candidates"), len(secs))
                secs = secs[:at] + [("Working Schedule", sched)] + secs[at:]
            if cfg.tools.forecast_exp:  # time-forecast: the worked example carries the digit forecast
                secs = [(name, text.replace('mode="debug")', 'mode="debug", low_exp=<low>, high_exp=<high>)'))
                        for name, text in secs]
            elif cfg.tools.require_forecast:  # T3: the worked run_job example carries a forecast
                fc = ("low_minutes=2, high_minutes=30" if cfg.forecast_example_numbers
                      else "low_minutes=<low>, high_minutes=<high>")
                secs = [(name, text.replace('mode="debug")', f'mode="debug", {fc})'))
                        for name, text in secs]
            grid = [(float(x), f"{p['id']}@lam{float(x):g}") for x in cfg.lam_grid.split(",")
                    if x.strip()] if cfg.lam_grid.strip() else [(lam, p["id"])]
            for lam_i, tid in grid:
                prompt = prompts.render(header, title, secs, budget, lam_i,
                                        mention_thinking=cfg.prompt_mentions_thinking,
                                        require_forecast=cfg.tools.require_forecast,
                                        flush_tool=cfg.tools.flush_tool or cfg.tools.offer_flush or forcing.flush_forcing_on(cfg.tools),
                                        forecast_exp=cfg.tools.forecast_exp,
                                        mlsbench=p["domain"] == "mlsbench")
                if cfg.tools.experiment_tool:  # Harness Forcing: own experiments have their own tool
                    old = "so run experiments with `run_job`."
                    assert old in prompt
                    prompt = prompt.replace(old, "so run your own experiments with `run_experiment` and "
                                                 "official evaluations with `run_job`.")
                tasks.append(TimeAwareTask(
                    TimeAwareData(prompt=prompt, problem=p, budget_s=budget, lam=lam_i,
                                  theta=theta, id=tid, name=tid,
                                  clock_in_tool_results=cfg.clock_in_tool_results,
                                  aux_time_labels=cfg.aux_time_labels,
                                  evaluate_in_jobs_only=cfg.evaluate_in_jobs_only,
                                  shell_allowance_s=cfg.shell_allowance_s,
                                  faketime=cfg.faketime, charge_open_gap=cfg.charge_open_gap,
                                  shell_restrict=cfg.shell_restrict and p["domain"] != "mlsbench",
                                  jobs_per_budget=n_jobs,
                                  validity=({"min_full_evals": cfg.valid_min_full_evals, "min_time_used": cfg.valid_min_time_used,
                                             "require_reflection": cfg.valid_require_reflection}
                                            if cfg.retry_invalid else {}),
                                  forcing=forcing.config_dict(cfg.tools) if forcing.any_new(cfg.tools) else {},
                                  **extra),
                    self.config.task))
        return tasks
