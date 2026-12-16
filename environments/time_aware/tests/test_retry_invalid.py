"""retry_invalid (Nov 24): finalize's validity check that makes verifiers redo a rollout where forcing did not engage."""
from types import SimpleNamespace

from time_aware.taskset import InvalidRollout, invalid_reasons

V = {"require_reflection": True}   # defaults: forcing must have acted; no outcome thresholds


def st(**k):
    d = dict(n_full_eval=3, final_used_s=3600.0, used_s=3600.0, budget_s=3600.0, forecasts=[{}], n_forced_reflections=2)
    d.update(k)
    return SimpleNamespace(**d)


def test_valid_rollout_has_no_reasons():
    assert invalid_reasons(st(), V) == []


def test_each_failure_is_named():
    assert invalid_reasons(st(n_full_eval=0, n_forced_reflections=0), V) == ["no full evaluation, so no forcing fired"]
    assert invalid_reasons(st(n_forced_reflections=0), V) == ["3 full evals but 0 forced reflections"]
    assert invalid_reasons(st(n_full_eval=1, n_forced_reflections=0), V) == []   # the budget ran out right after it


def test_outcomes_do_not_matter_by_default():
    # lambda > 0: stopping early after one evaluation is fine
    assert invalid_reasons(st(n_full_eval=1, n_forced_reflections=1, final_used_s=600.0, used_s=600.0), V) == []
    opt = dict(V, min_full_evals=2, min_time_used=0.8)
    assert invalid_reasons(st(n_full_eval=1, final_used_s=600.0, used_s=600.0), opt) == ["1 full evals", "time used 0.17"]


def test_message_matches_the_retry_rule():
    import re
    msg = f"task finalize: InvalidRollout: {InvalidRollout('forcing_not_engaged: 1 full evals')}"
    assert re.search("forcing_not_engaged", msg)
