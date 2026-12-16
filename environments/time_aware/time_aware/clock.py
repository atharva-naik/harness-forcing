"""The simulated clock: hidden per-task time scales and the charging rules.

Everything the agent does advances one simulated clock, in simulated seconds:

* its own work: per model call and per generated token (deterministic rates, not real
  latency, which during GRPO depends on inference-server load);
* compute, wherever it runs: CPU seconds times one per-task scale. Jobs report the CPU
  time of their process tree. Shell commands are charged by how long each tool call
  took (minus a small allowance, so `ls` stays free), at the same scale. One scale for
  both is what keeps the shell from being a cheap back door: an evaluation loop costs
  the same whether it runs in `run_job` or in `bash`. (Charging by *candidates
  evaluated* was considered and rejected for this reason: on PBE a candidate can be
  checked in a few lines of Python, outside any metered kit.)
* a full job also pays a setup cost and lognormal noise; a debug job skips the setup
  cost and runs on a subsample, but still pays for the compute it uses.

The scales form the hidden "time model" theta. They are drawn per *task* (not per
rollout), so every rollout in a GRPO group faces the same costs and advantages compare
like with like. The agent never sees theta; it sees what each job was charged.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

DEBUG_SUBSAMPLE = 0.2       # fraction of examples a debug job evaluates on
TOOL_GAP_ALLOWANCE = 0.25   # real seconds per tool call that are not charged as compute


def _loguniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


@dataclass
class TimeModel:
    sec_per_cpu_sec: float   # simulated seconds per CPU second, jobs and shell alike
    job_setup_sec: float     # fixed cost of launching a full job
    debug_setup_sec: float   # fixed cost of launching a debug job
    job_noise: float         # lognormal sigma on job charges
    sec_per_token: float     # the agent's own generation
    sec_per_call: float      # per model call (reading, deciding)
    real_time: bool = False  # MLS-Bench: u is the rollout's real elapsed time (rates unused)
    # Bounded job-count pricing (Nov 24; clock.price_jobs with bounded=True). 0 keeps the linear rule above.
    ref_job_sec: float = 0.0     # what a reference full job (ref_cpu_sec of CPU) costs: b / N
    ref_cpu_sec: float = 0.0     # CPU seconds of a reference full job
    setup_frac: float = 0.1      # share of a job's price that is fixed
    cpu_exponent: float = 1.0    # price grows as (cpu / ref_cpu_sec) ** cpu_exponent ...
    cost_floor: float = 0.0      # ... clipped to [cost_floor, cost_cap] times the reference (0: no clip)
    cost_cap: float = 0.0
    debug_frac: float = 0.0      # a debug job costs this share of a full job with the same CPU

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TimeModel":
        return cls(**d)

    @property
    def bounded(self) -> bool:
        return self.ref_job_sec > 0


def sample_time_model(rng: random.Random, token_range: tuple[float, float] = (0.05, 0.5),
                      call_range: tuple[float, float] = (10.0, 60.0)) -> TimeModel:
    """Wide, log-uniform ranges so the agent cannot memorise how long things take.

    The default agent rates (used by H1) overprice generation: the agent's own tokens took
    ~half of the budget. Real decoding is ~0.01-0.05 s/token, so later configs pass
    token_range=(0.01, 0.1) and call_range=(1, 10). The draw order is unchanged, so the
    other parameters of a task are the same under either range."""
    return TimeModel(
        sec_per_cpu_sec=_loguniform(rng, 600.0, 7200.0),
        job_setup_sec=_loguniform(rng, 60.0, 900.0),
        debug_setup_sec=_loguniform(rng, 10.0, 60.0),
        job_noise=0.2,
        sec_per_token=_loguniform(rng, *token_range),
        sec_per_call=_loguniform(rng, *call_range),
    )


def sample_jobs_per_budget(rng: random.Random, median: float, log2_sd: float, lo: float, hi: float) -> float:
    """How many reference full jobs fit in the task's base budget b (Nov 22, user): log-normal around a median, in the
    shape of MLS-Bench-Lite (5 h / a baseline evaluation's wall time: median ~2.5, log2 sd ~2.4, 0.4 to 125), not fitted
    to its exact numbers."""
    return min(hi, max(lo, median * 2.0 ** rng.gauss(0.0, log2_sd)))


def price_jobs(tm: TimeModel, base_budget_s: float, n_jobs: float, ref_cpu_s: float,
               setup_frac: float = 0.1, bounded: bool = False, cpu_exponent: float = 1.0,
               cost_floor: float = 0.0, cost_cap: float = 0.0, debug_frac: float = DEBUG_SUBSAMPLE) -> TimeModel:
    """Re-price jobs so that a reference full job, one using ref_cpu_s CPU seconds, costs base_budget_s / n_jobs
    (before noise): setup_frac of it as the fixed setup cost, the rest proportional to the CPU time used. A debug job's
    setup is a fifth of a full job's (it also evaluates a 20% subsample). A job that computes more costs more, so the
    compute-for-quality trade-off stays; a budget k x b fits k x n_jobs reference jobs."""
    ref = base_budget_s / max(n_jobs, 1e-9)
    tm.job_setup_sec = setup_frac * ref
    tm.debug_setup_sec = 0.2 * setup_frac * ref
    tm.sec_per_cpu_sec = (1.0 - setup_frac) * ref / max(ref_cpu_s, 1e-6)
    if bounded:
        # Nov 24 (proxy smoke): proxy jobs are short, and much of their CPU is fixed process overhead (a PBE full
        # job: 0.07 s, nearly all of it Python start-up), so under the linear rule a debug job cost as much as a
        # full one and a solver with a heavy search (reasoning-gym: 0.13-27 s) cost up to ~40 reference jobs.
        # Bounded rule: price = ref * (setup_frac + (1 - setup_frac) * clip((cpu / ref_cpu) ** cpu_exponent,
        # cost_floor, cost_cap)); a debug job pays debug_frac of that. More compute still costs more, but one job
        # can never cost more than cost_cap reference jobs. sec_per_cpu_sec above stays the shell's scale.
        tm.ref_job_sec, tm.ref_cpu_sec, tm.setup_frac = ref, ref_cpu_s, setup_frac
        tm.cpu_exponent, tm.cost_floor, tm.cost_cap, tm.debug_frac = cpu_exponent, cost_floor, cost_cap, debug_frac
    return tm


def _bounded_price(tm: TimeModel, mode: str, cpu_sec: float) -> float:
    x = (max(cpu_sec, 0.0) / max(tm.ref_cpu_sec, 1e-9)) ** tm.cpu_exponent
    if tm.cost_floor > 0:
        x = max(x, tm.cost_floor)
    if tm.cost_cap > 0:
        x = min(x, tm.cost_cap)
    price = tm.ref_job_sec * (tm.setup_frac + (1.0 - tm.setup_frac) * x)
    return price * (tm.debug_frac if mode == "debug" else 1.0)


def sample_budget(rng: random.Random, lo_hours: float, hi_hours: float) -> float:
    return _loguniform(rng, lo_hours, hi_hours) * 3600.0


def sample_lambda(rng: random.Random, p_zero: float, values: tuple[float, ...]) -> float:
    """λ = 0 (work to the deadline) with probability p_zero, else one of `values`."""
    return 0.0 if rng.random() < p_zero else rng.choice(values)


def job_charge(tm: TimeModel, mode: str, cpu_sec: float, rng: random.Random) -> float:
    if tm.bounded:
        return _bounded_price(tm, mode, cpu_sec) * math.exp(tm.job_noise * rng.gauss(0.0, 1.0))
    setup = tm.debug_setup_sec if mode == "debug" else tm.job_setup_sec
    return (setup + cpu_sec * tm.sec_per_cpu_sec) * math.exp(tm.job_noise * rng.gauss(0.0, 1.0))


def expected_job_charge(tm: TimeModel, mode: str, cpu_sec: float) -> float:
    """Noise-free mean of `job_charge`: the target for grading forecasts later."""
    if tm.bounded:
        return _bounded_price(tm, mode, cpu_sec) * math.exp(tm.job_noise ** 2 / 2)
    setup = tm.debug_setup_sec if mode == "debug" else tm.job_setup_sec
    return (setup + cpu_sec * tm.sec_per_cpu_sec) * math.exp(tm.job_noise ** 2 / 2)


def agent_charge(tm: TimeModel, completion_tokens: int, n_calls: int) -> float:
    return completion_tokens * tm.sec_per_token + n_calls * tm.sec_per_call


def shell_charge(tm: TimeModel, tool_gaps_real_sec: list[float],
                 allowance: float = TOOL_GAP_ALLOWANCE) -> float:
    """Compute time spent in shell/tool calls, at the same scale as jobs. Each gap's first
    `allowance` real seconds are free (harness/container overhead of a trivial command)."""
    return sum(max(0.0, g - allowance) for g in tool_gaps_real_sec) * tm.sec_per_cpu_sec


FORECAST_ALPHA = 0.2  # forecasts are central 80% intervals


def forecast_grade(low_min: float, high_min: float, expected_s: float,
                   alpha: float = FORECAST_ALPHA) -> float:
    """Grade in (0, 1] of a duration forecast [low, high] (minutes) against the job's noise-free
    expected charge: exp(-interval score) on log durations, for a central (1 - alpha) interval.
    Interval score = width + (2/alpha) * distance outside the interval (Gneiting & Raftery
    2007), so narrow intervals that contain the outcome score best."""
    y = math.log(max(expected_s, 1e-9) / 60.0)
    lo, hi = math.log(low_min), math.log(high_min)
    score = (hi - lo) + (2.0 / alpha) * (max(0.0, lo - y) + max(0.0, y - hi))
    return math.exp(-score)


def clock_line(used_s: float, budget_s: float, lam: float) -> str:
    """The clock reading shown to the agent (time tools, and every tool result under T1)."""
    left = max(0.0, budget_s - used_s)
    line = f"[clock] used {fmt_duration(used_s)} of {fmt_duration(budget_s)} ({fmt_duration(left)} left)"
    return line + (f"; time price λ={lam:g}" if lam else "")


def fmt_duration(sec: float) -> str:
    sec = max(0.0, sec)
    h, rem = divmod(int(round(sec)), 3600)
    m = rem // 60
    return f"{h}h {m:02d}m" if h else f"{m}m"
