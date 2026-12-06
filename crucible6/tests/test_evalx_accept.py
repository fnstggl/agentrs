"""Acceptance runner: miniature (quick, pilot-mode) runs of every procedure write checksummed raw outputs and a
complete record; evidence runs are refused on a dirty tree or an undefined procedure. E6/E10 quick runs take
~1-3 min and are behind CRUCIBLE6_SLOW=1."""
import hashlib
import json
import os

import pytest

from crucible6.evalx import accept

REQUIRED = ("id", "procedure", "verdict", "criteria", "metrics", "config", "seeds", "code", "dependency_versions",
            "hardware", "started_at", "finished_at", "wall_s", "cpu_s", "raw", "failures", "reproduction", "pilot")
SLOW = pytest.mark.skipif(not os.environ.get("CRUCIBLE6_SLOW"), reason="slow; set CRUCIBLE6_SLOW=1")


def _run(ident, tmp_path, procs=2):
    rc = accept.main([ident, "--quick", "--procs", str(procs), "--out", str(tmp_path)])
    runs = list((tmp_path / ident).iterdir())
    assert len(runs) == 1 and runs[0].name.startswith("pilot-quick-")
    d = runs[0]
    rec = json.loads((d / "evidence.pilot.json").read_text())
    for k in REQUIRED:
        assert k in rec, k
    assert rec["pilot"] and rec["proposed_status"] is None and rec["id"] == ident
    sums = (d / "SHA256SUMS").read_text()
    assert hashlib.sha256(sums.encode()).hexdigest() == rec["raw"]["sha256sums_sha256"]
    for line in sums.strip().splitlines():
        h, name = line.split("  ", 1)
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == h
    assert rec["verdict"] == ("PASS" if rc == 0 else "FAIL")
    return rec


@pytest.mark.parametrize("ident", ["E2", "E1", "E12"])
def test_quick_procedures_pass(ident, tmp_path):
    rec = _run(ident, tmp_path)
    failed = [c for c in rec["criteria"] if not c["pass"]]
    assert not failed, failed


@SLOW
@pytest.mark.parametrize("ident", ["E10", "E6"])
def test_quick_slow_procedures(ident, tmp_path):
    rec = _run(ident, tmp_path, procs=4)
    if ident == "E10":
        assert rec["verdict"] == "PASS", rec["criteria"]
    else:   # E6 at 20 training worlds is too small for its thresholds; the machinery must still complete
        assert rec["criteria"][0]["pass"] and rec["metrics"]["n"]["ood"] == 10


def test_refusal_rules():
    clean = {"commit": "a" * 40, "dirty": False, "dirty_files": []}
    ok = {"defines_version": True}
    assert accept.refusal(clean, ok, "E2/v1", pilot=False) is None
    assert "dirty" in accept.refusal(dict(clean, dirty=True, dirty_files=["x"]), ok, "E2/v1", pilot=False)
    assert "commit" in accept.refusal(dict(clean, commit=None), ok, "E2/v1", pilot=False)
    assert "define" in accept.refusal(clean, {"defines_version": False}, "E2/v1", pilot=False)
    assert accept.refusal(dict(clean, dirty=True), {"defines_version": False}, "E2/v1", pilot=True) is None
