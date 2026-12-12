"""Mutation pass: every scenario test must FAIL when the mechanism it depends on is switched off.

``SWM3_CONSOLIDATION_DISABLE=<mechanism>`` disables one mechanism of swm2.consolidation (model.MECHANISMS). For each
(test, mechanism) pair of ``test_consolidation_v2.MUTATIONS`` and ``test_audit2_fixes.MUTATIONS`` the test is run in a child pytest with that variable
set; the child must report exactly that test as failed. Results are written to ``mutation_report.json`` next to
the pytest basetemp when ``SWM3_MUTATION_REPORT`` names a file."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from swm2.consolidation import MECHANISMS
from test_audit2_fixes import MUTATIONS as MUTATIONS_AUDIT2
from test_consolidation_v2 import MUTATIONS as MUTATIONS_V2

FILES = {"test_consolidation_v2.py": MUTATIONS_V2, "test_audit2_fixes.py": MUTATIONS_AUDIT2}
MUTATIONS = {(f, t): m for f, d in FILES.items() for t, m in d.items()}

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "src"


def _run(key: tuple[str, str], mechanism: str) -> dict:
    file, test = key
    env = {**os.environ, "SWM3_CONSOLIDATION_DISABLE": mechanism,
           "PYTHONPATH": os.pathsep.join([str(SRC), os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run([sys.executable, "-m", "pytest", f"{HERE / file}::{test}", "-q", "-x",
                        "-p", "no:cacheprovider", "--tb=line"], capture_output=True, text=True, env=env, cwd=str(HERE))
    tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-1] if r.stdout.strip() else r.stderr[-200:]
    where = next((ln for ln in r.stdout.splitlines() if f"{file}:" in ln), "")
    return {"test": test, "file": file, "disabled": mechanism, "returncode": r.returncode, "failed": "1 failed" in r.stdout,
            "assertion": "AssertionError" in where or ": assert " in where, "where": where[-220:], "summary": tail}


@pytest.mark.skipif(bool(os.environ.get("SWM3_CONSOLIDATION_DISABLE")), reason="child of the mutation pass")
def test_every_scenario_fails_without_its_mechanism():
    assert set(MUTATIONS.values()) <= set(MECHANISMS)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda kv: _run(*kv), sorted(MUTATIONS.items())))
    out = os.environ.get("SWM3_MUTATION_REPORT")
    if out:
        Path(out).write_text(json.dumps(rows, indent=1) + "\n")
    survived = [r for r in rows if not r["failed"]]
    assert not survived, f"tests that still pass with their mechanism disabled: {survived}"
    crashed = [r for r in rows if not r["assertion"]]  # each must fail on one of its assertions, not by crashing
    assert not crashed, f"tests that failed for another reason than an assertion: {crashed}"
    assert len(rows) == len(MUTATIONS) >= 12
