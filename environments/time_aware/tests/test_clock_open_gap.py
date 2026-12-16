"""The Oct 26 clock fix (taskset option charge_open_gap): shell time between model calls must be
charged even for the last turn, whose next call is not recorded yet when the clock is read."""

import types

import pytest

pytest.importorskip("verifiers")
from time_aware import clock as ck  # noqa: E402
from time_aware.state import ClockState  # noqa: E402
from time_aware.taskset import TimeAwareTask  # noqa: E402

def _call(start, end, tokens=0):
    return types.SimpleNamespace(time=types.SimpleNamespace(start=start, end=end),
                                 usage=types.SimpleNamespace(completion_tokens=tokens))


def _trace(calls, jobs_real_s, fix):
    tm = ck.TimeModel.from_dict(_theta())
    st = ClockState(budget_s=1e9, lam=0.0, theta=_theta())
    st.shell_allowance_s, st.jobs_real_s, st.charge_open_gap = 0.0, jobs_real_s, fix
    return types.SimpleNamespace(calls=calls, state=st), tm


def _theta():
    d = ck.sample_time_model(__import__("random").Random(0), (1e-9, 1e-9), (1e-9, 1e-9)).to_dict()
    d["sec_per_cpu_sec"] = 1000.0
    return d


def test_open_gap_is_charged_and_jobs_cancel():
    # call 1 ends at t=1; its turn runs a 3 s shell command and a 2 s job (real); the clock is
    # read at t=6, before call 2 starts. True shell time: 3 s real -> 3000 simulated s.
    calls = [_call(0.0, 1.0)]
    tr, tm = _trace(calls, jobs_real_s=2.0, fix=True)
    agent, shell = TimeAwareTask._clock_parts(tr, now=6.0)
    assert shell == pytest.approx(3000.0)
    # the pre-fix clock: no open gap, the job's 2 s subtracted anyway -> clamped to 0
    agent0, shell0 = TimeAwareTask._clock_parts(tr, now=None)
    assert shell0 == 0.0
    # once call 2 is recorded the closed gap gives the same 3000 s with or without `now`
    calls.append(_call(6.0, 7.0))
    assert TimeAwareTask._clock_parts(tr, now=None)[1] == pytest.approx(3000.0)
    assert TimeAwareTask._clock_parts(tr, now=7.0)[1] == pytest.approx(3000.0)
    assert agent < 1e-3 and agent0 < 1e-3


def test_used_at_submit_counts_the_submitting_turn():
    # turn 2 (call 2: 6-7) runs a 10 s shell command and then submits at t=17
    calls = [_call(0.0, 1.0), _call(6.0, 7.0)]
    tr, tm = _trace(calls, jobs_real_s=2.0, fix=True)
    agent, shell = TimeAwareTask._clock_parts(tr, now=17.0, upto=17.0, jobs_real_s=2.0)
    assert shell == pytest.approx((5.0 + 10.0 - 2.0) * 1000.0)
    # calls started after the submit are ignored
    calls.append(_call(18.0, 19.0, tokens=5))
    assert TimeAwareTask._clock_parts(tr, now=17.0, upto=17.0, jobs_real_s=2.0)[1] == pytest.approx(13000.0)
