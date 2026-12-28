"""Most tests write their own records without a runner; the rule that a finished job must vouch for every record has tests of its own (test_records.py)."""
import pytest


@pytest.fixture(autouse=True)
def without_a_runner(request, monkeypatch):
    if request.module.__name__.rsplit(".", 1)[-1] != "test_records":
        from swm2.investigation import evidence as V
        monkeypatch.setattr(V, "ACCOUNTED", False)
