"""Per-rollout state shared by the task hooks and the time toolset."""

from __future__ import annotations

import verifiers.v1 as vf


class ClockState(vf.State):
    # Set once by Task.setup.
    task_id: str = ""
    domain: str = ""
    budget_s: float = 0.0
    lam: float = 0.0
    theta: dict = {}
    runtime_type: str = ""
    runtime_id: str = ""      # apptainer instance name, or the subprocess workdir
    workdir: str = ""         # the workspace path as seen inside the runtime
    rollout_key: str = ""     # <task_id>__<trace id>: names this rollout's snapshot dir
    snap_seen: dict = {}      # path -> md5 at the last snapshot (only changes are stored)
    shell_allowance_s: float = 0.25  # free real seconds per tool gap (clock.shell_charge)
    host_workspace: str = ""  # the workspace as seen from the host (fake-clock file)
    host_workdir: str = ""    # the same host path, always set (MLS-Bench jobs copy it); unlike
                              # host_workspace it does not switch the fake clock on
    fake_epoch: float = 0.0   # real start time; with faketime the agent's clock reads fake_epoch + used_s

    # The clock, in simulated seconds. agent_s/shell_s are recomputed from the trace on
    # every turn (stop hook); jobs_s accumulates in the toolset.
    agent_s: float = 0.0
    shell_s: float = 0.0
    jobs_s: float = 0.0
    jobs_real_s: float = 0.0  # real seconds jobs ran, excluded from shell time

    jobs: list[dict] = []
    forecasts: list[dict] = []
    forecast_credit: list = []  # [t_call, grade or None] per run_job call, in call order (T3)

    submitted: str | None = None      # solution file text
    submitted_path: str | None = None
    submit_used_s: float | None = None
    # Clock fix (Oct 26, charge_open_gap): what submit saw, so finalize can recompute u at submit
    # with the submitting turn's own gap and call included.
    charge_open_gap: bool = False
    submit_t: float | None = None
    submit_jobs_s: float = 0.0
    submit_jobs_real_s: float = 0.0

    # Set by Task.finalize: what was scored, and how.
    final_score: float | None = None  # held-out score of the scored program
    final_used_s: float | None = None # time charged in the reward
    auto_submitted: bool = False      # no explicit submit: best evaluated candidate used
    # MLS-Bench (the user's decisions, Oct 31 and Nov 1): a final workspace that the official guard
    # rejects (score 0 under MLS-Bench's rules) is replaced by the last evaluated workspace that
    # passed the guard, so scores measure solutions, not compliance. The official score is kept.
    official_score: float | None = None  # MLS-Bench's own score of the final workspace
    submission_violated: bool = False    # the official guard rejected the final workspace
    fallback_used: bool = False          # final_score is the last valid evaluated workspace's
    n_registry: int = 0               # candidates the task kit evaluated
    progress: list = []       # [t, Φ]: held-out score of the auto-submit pick when it changes (T0)
    clock_timeline: list = [] # [t, used_s] after every turn: maps real time to simulated time
    # flush tool (Oct 30): best visible accuracy so far, jobs since it last improved, flushes
    best_visible: float = -1.0
    jobs_since_improvement: int = 0
    exp_forecasts: list = []  # time-forecast arm: [real t, low_exp, high_exp, log2(expected min) or None] per run_job call
    flush_log: list = []      # [real t, used_s, best visible accuracy at the flush] per flush
    # Harness Forcing (Nov 19; time_aware/forcing.py). On MLS-Bench best_visible and
    # jobs_since_improvement count full official evaluations only.
    ledger: list = []         # one dict per experiment / official evaluation, shown to the agent
    full_eval_s: list = []    # wall seconds of each full official evaluation
    n_full_eval: int = 0
    n_full_valid: int = 0     # full evaluations whose workspace passed the guard
    best_job: int = -1
    best_at_used_s: float = 0.0   # used_s when the best last improved by more than the margin
    flush_required: bool = False  # plateau: the agent must call flush
    flush_refusals: int = 0
    n_forced_flushes: int = 0
    n_submit_refused: int = 0
    last_nudge_used_s: float = -1e9
    eval_hashes: dict = {}    # workspace snapshot (+ settings) hash -> [job, visible score or None]
    n_duplicate_evals_refused: int = 0
    outcomes: list = []       # visible metrics of each valid full evaluation (same-outcome plateau rule)
    same_outcome_streak: int = 0
    plateau_why: str = ""
    continue_seen: list = []  # request lengths at which a text-only reply was continued (verifiers_continue.patch)
    pending_forecast: dict | None = None  # forecast_ledger: graded against the next official evaluation
    # Plateau judge (time_aware/judge.py, user, Nov 20): the policy model, as an impatient human researcher,
    # judges after each full evaluation whether the agent has plateaued. The agent and its clock are
    # paused while it runs: paused_s (measured wall time of the judge calls) is not time used.
    paused_s: float = 0.0
    submit_paused_s: float = 0.0
    full_since_flush: int = 0
    judge_pending: int | None = None  # job index of a full evaluation awaiting the judge
    judge_notes: list = []    # per full evaluation: job, score, valid, diff (truncated), diff_lines
    judge_log: list = []      # per judge call: job, plateaued, reason, verdicts, seconds, used_s
    judge_why: str = ""       # the judge's reason while its last verdict is "plateaued"
    n_eval_refused_no_forecast: int = 0
    queued_job: dict | None = None       # force_forecast_live: a full evaluation waiting for its forecast
    n_forced_forecasts: int = 0
    n_forced_reflections: int = 0
    n_forced_flush_live: int = 0
    restrict_to_flush: bool = False      # force_flush_live: requests offer only flush until the agent flushes
    reflections: list = []
    n_restores: int = 0
    submit_candidate: str | None = None  # force_submit_at_end: the latest intercepted submission (scored at the deadline)
    submit_candidate_path: str | None = None
    n_submit_repeats: int = 0                      # v5e: intercepted submits of the already recorded workspace
    n_submit_intercepted: int = 0                  # force_flush_restore_best: flushes that restored the best workspace
    last_full_eval_used_s: float = 0.0   # used_s after the latest full evaluation (idle review)
    last_idle_review_used_s: float = -1e9
    shell_restrict: bool = False         # restricted shell (TimeAwareConfig.shell_restrict): shell time charged 1:1
    n_shell_refused: int = 0
    # Per rollout, not on the toolset: one tool server serves many rollouts (Nov 21 fix; these were toolset attributes)
    best_program: str = ""               # workspace snapshot of the best valid full evaluation (restore on flush)
    judge_prev_program: str = ""
    restart_scores: list = []
    n_resampled_forecasts: int = 0       # force_forecast_resample: run_job turns discarded so the forecast came first            # visible scores of full evaluations since the last restart (None: rejected)         # snapshot of the previous full evaluation (the judge's code diff)

    @property
    def used_s(self) -> float:
        return self.agent_s + self.shell_s + self.jobs_s

    @property
    def left_s(self) -> float:
        return max(0.0, self.budget_s - self.used_s)
