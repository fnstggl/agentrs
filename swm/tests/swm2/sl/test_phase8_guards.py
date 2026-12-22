"""Guards on the Phase 8 runners: verification must never be empty."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/swm3/phase8"))


class FakeStore:
    def __init__(self, alts):
        self._alt = {"t": 1}
        self.alts = alts

    def task(self, tid, with_alt=False):
        return type("Task", (), {"alt_demos": self.alts if with_alt else []})()


def stream(alts):
    import p8common as C
    s = C.Stream.__new__(C.Stream)
    s.S = FakeStore(alts)
    return s


def test_practice_tasks_need_alternative_supports():
    assert stream([[("x", "y")]]).practice_task("t").alt_demos
    with pytest.raises(RuntimeError, match="verification would be empty"):
        stream([]).practice_task("t")


def test_no_runner_loads_practice_tasks_around_the_guard():
    d = Path(__file__).resolve().parents[3] / "experiments/swm3/phase8"
    for n in ("p8_general.py", "p8_soft.py"):
        assert "with_alt=True" not in (d / n).read_text()
