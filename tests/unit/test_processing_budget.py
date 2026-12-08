from contextvars import Context

import pytest

from ontology_based.domain import processing_budget as budget


def test_one_budget_decreases_across_operations_and_is_isolated(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(budget, "monotonic", lambda: clock[0])
    assert budget.request_timeout(60) == 60
    with budget.processing_budget(20):
        assert budget.request_timeout(60) == 20
        clock[0] += 7
        assert budget.request_timeout(60) == 13
        assert budget.request_timeout(5) == 5
        assert Context().run(budget.request_timeout, 60) == 60
    assert budget.request_timeout(60) == 60


def test_expired_budget_fails_before_more_io_and_resets_after_exception(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(budget, "monotonic", lambda: clock[0])
    with pytest.raises(TimeoutError, match="shared processing budget"), budget.processing_budget(20):
        clock[0] += 20
        budget.request_timeout(60)
    assert budget.request_timeout(60) == 60
