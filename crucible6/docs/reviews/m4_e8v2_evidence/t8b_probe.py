"""R2 pre-registration review of E8/v2: what does proc_e8.e11_formal_record() (T8(b)) accept? Synthetic E11
evidence records in a temporary directory (provenance.EVIDENCE_DIR monkeypatched); nothing in the repo is touched.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from crucible6.evalx import proc_e8, provenance


def rec(version, verdict, crits):
    return {"procedure": {"version": version}, "verdict": verdict, "code": {"commit": "x"}, "criteria": crits}


CASES = {
    "E11/v5 with a passing formal-kernel isolation criterion C16 (what WS-O is building)":
        rec("E11/v5", "PASS", [{"id": "E11.C16", "description": "learners reach crucible6.formal only through "
                                "FormalEnv or the submission channel", "pass": True}]),
    "E11/v4 whose only 'formal' criterion is unrelated (formal_bridge refused, N15 V4-3)":
        rec("E11/v4", "PASS", [{"id": "E11.C3", "description": "VERIFY is charged and fails: formal_bridge refused",
                                "pass": True}]),
    "E11/v4 with no formal criterion": rec("E11/v4", "PASS", [{"id": "E11.C1", "description": "x", "pass": True}]),
}
out = {}
for name, r in CASES.items():
    with tempfile.TemporaryDirectory() as td:
        Path(td, "E11.json").write_text(json.dumps(r))
        old = provenance.EVIDENCE_DIR
        provenance.EVIDENCE_DIR = Path(td)
        try:
            out[name] = proc_e8.e11_formal_record()["pass"]
        finally:
            provenance.EVIDENCE_DIR = old
print(json.dumps(out, indent=1))
