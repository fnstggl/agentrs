"""Cross-implementation test of the Phase 3 primary-contrast decision (draft 1.4.2-1.4.4; lead's instruction relayed
by the coordinator, 2026-12-09): the Phase 3 driver's own transcription (experiments/discovery/phase3/contrast.py,
WS-P3B) and WS-STAT's independent transcription (crucible6/src/crucible6/statval/p3_contrast.py, origin/c6/stat-1,
round 3) must give IDENTICAL verdicts and numbers on WS-STAT's shared fixtures.

Until WS-STAT's module and fixture file are on the branch, this test SKIPS with the reason. When they land, a
disagreement is not resolved by aligning one implementation to the other: the failure message lists the differing
fields, and the report names the draft sentence each implementation read differently (contrast.py's module
docstring lists this transcription's readings)."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "experiments" / "discovery" / "phase3"))

import contrast as CT  # noqa: E402

STAT_MODULE = "crucible6.statval.p3_contrast"
FIXTURES = sorted({*C6.glob("tests/fixtures/*p3*contrast*.json"), *C6.glob("tests/data/*p3*contrast*.json"),
                   *C6.glob("src/crucible6/statval/*p3*contrast*fixture*.json")})


def _stat():
    try:
        return importlib.import_module(STAT_MODULE)
    except ImportError:
        pytest.skip("WS-STAT's statval/p3_contrast.py is not on this branch yet (origin/c6/stat-1 round 3)")


def _stat_run(mod, fx: dict) -> dict:
    """WS-STAT's results in contrast.canonical()'s form. The entry point is WS-STAT's; wire it here when it lands
    (never by changing contrast.py)."""
    for name in ("run_fixture", "decide_fixture", "evaluate_fixture"):
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn(fx)
    raise AssertionError(f"{STAT_MODULE} exists but exposes none of run_fixture / decide_fixture / evaluate_fixture: "
                         "wire its entry point in _stat_run")


def _diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k), b.get(k), f"{path}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, f"{path}[{i}]")
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)):
        out.append(f"{path}: P3B {a!r} vs STAT {b!r}")
    return out


@pytest.mark.parametrize("fixture", FIXTURES or [None])
def test_driver_and_statval_transcriptions_agree_exactly(fixture):
    mod = _stat()
    if fixture is None:
        pytest.skip("no WS-STAT shared fixture file yet (tests/fixtures/*p3*contrast*.json)")
    fx = json.loads(Path(fixture).read_text())
    mine, theirs = CT.run_fixture(fx), _stat_run(mod, fx)
    assert set(mine) == set(theirs), (sorted(mine), sorted(theirs))
    d = []
    for k in sorted(mine):
        d += _diff(mine[k], {f: theirs[k].get(f) for f in mine[k]}, k)
    assert not d, "the two transcriptions disagree:\n" + "\n".join(d[:60])
