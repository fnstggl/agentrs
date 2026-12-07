"""R2 review of the E8/v2 run: B1 check at 78d24fbd2. proc_e8.e11_formal_record() reads committed records through
_head_files/_head_text; both are replaced here by synthetic records (nothing in git is touched)."""
from __future__ import annotations

import json

from crucible6.evalx import proc_e8 as P


def rec(version, crits, pilot=None, verdict="PASS"):
    return {"procedure": {"version": version}, "verdict": verdict, "pilot": pilot, "code": {"commit": "x"},
            "criteria": crits}


C16 = {"id": "E11.C16", "description": "formal verifier isolation", "pass": True}
CASES = {
    "E11/v5 with E11.C16 passing (the registered requirement)": [rec("E11/v5", [C16])],
    "E11/v5 with E11.C16 failing": [rec("E11/v5", [dict(C16, **{"pass": False})])],
    "E11/v5 pilot record with E11.C16 passing": [rec("E11/v5", [C16], pilot=True)],
    "E11/v4 whose only 'formal' criterion is formal_bridge refused": [
        rec("E11/v4", [{"id": "E11.C3", "description": "formal_bridge refused", "pass": True}])],
    "E11/v5.1 (not exactly E11/v5) with E11.C16 passing": [rec("E11/v5.1", [C16])],
    "E11/v5 with the criterion id spelled E11.C16a": [rec("E11/v5", [dict(C16, id="E11.C16a")])],
    "E11/v5 with two E11.C16 entries, one failing": [rec("E11/v5", [C16, dict(C16, **{"pass": False})])],
    "E11/v5 with E11.C16 passing but overall verdict FAIL": [rec("E11/v5", [C16], verdict="FAIL")],
}
out = {}
real_files, real_text = P._head_files, P._head_text
for name, recs in CASES.items():
    files = {f"crucible6/evidence/E11_{i}.json": json.dumps(r) for i, r in enumerate(recs)}
    P._head_files = lambda prefix, files=files: sorted(files)
    P._head_text = lambda path, files=files: files.get(path)
    try:
        out[name] = P.e11_formal_record()["pass"]
    finally:
        P._head_files, P._head_text = real_files, real_text
print(json.dumps(out, indent=1))
