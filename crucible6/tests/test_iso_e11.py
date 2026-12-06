"""Acceptance E11 (procedure E11/v1, docs/status/O.json) as regression tests: one run of `crucible6.iso.e11` (every
attack probe jailed and with the jail disabled as its positive control, the multi-learner, wire and fail-closed
checks, the Track A equivalence demo), then one test per criterion, recomputed from the raw files."""
import json
import os

import pytest

from crucible6.iso import e11, fs

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = [c for c in range(96, 112) if c in os.sched_getaffinity(0)] or sorted(os.sched_getaffinity(0))


@pytest.fixture(scope="module")
def summary(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("e11"))
    s = e11.run(out, CORES)
    assert e11.check(out) == json.loads(json.dumps(s, default=str))      # recomputable from the raw files
    return s


@pytest.mark.parametrize("crit", [f"E11.C{i}" for i in range(1, 13)])
def test_criterion(summary, crit):
    assert summary["passed"][crit], json.dumps(summary["criteria"][crit], indent=1, default=str)[:6000]
