"""One isolated wall-clock budget shared by all I/O in an analysis."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

_deadline: ContextVar[float | None] = ContextVar("analysis_deadline", default=None)


@contextmanager
def processing_budget(seconds: float) -> Iterator[None]:
    token = _deadline.set(monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def request_timeout(configured_seconds: float) -> float:
    deadline = _deadline.get()
    if deadline is None:
        return configured_seconds
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("Analysis exhausted its shared processing budget.")
    return min(configured_seconds, remaining)
