"""Time-aware MLS-Bench taskset with the Harness Forcing tools, for verifiers."""

__all__ = ["TimeAwareTaskset"]


def __getattr__(name):  # lazy, so offline scripts do not need verifiers
    if name == "TimeAwareTaskset":
        from time_aware.taskset import TimeAwareTaskset
        return TimeAwareTaskset
    raise AttributeError(name)
