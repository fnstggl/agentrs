"""Review 3: cause check for the over-tightening of honest multi-instance Sheets skills. The vv_word rule added in
f941a9d (static_gate.py:208, 220-221) is switched off IN MEMORY (the module's ``re`` is shadowed by a shim whose
``fullmatch`` returns None for the vv_word pattern only); swm/src is not edited. The same controls are then re-run in
FRESH libraries: C4 (reviewer's sheets control) and review 1's G8a control (rows in order).

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_review3_skills/ablate_vvword.py
"""
from __future__ import annotations

import re as _re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, run_fresh, show  # noqa: E402
from controls import C4_UNIT, sheets_args  # noqa: E402
import skills_src as S  # noqa: E402
import adversarial_old3 as O  # noqa: E402

import swm2.skills.static_gate  # noqa: E402,F401

SG = sys.modules["swm2.skills.static_gate"]   # the package re-exports the FUNCTION under the same name

VV_WORD = r"[^\W\d_][\w-]*"
shim = types.ModuleType("re_shim")
shim.__dict__.update({k: getattr(_re, k) for k in dir(_re) if not k.startswith("__")})
shim.fullmatch = lambda p, s, flags=0: None if p == VV_WORD else _re.fullmatch(p, s, flags)
SG.re = shim
assert SG.static_gate.__globals__["re"] is shim

ODIR = OUT / "ablate_vvword"


def main() -> None:
    ODIR.mkdir(parents=True, exist_ok=True)
    rows: dict = {}
    resf = ODIR / "results.json"
    show(rows, resf, run_fresh("C4_sheets_status_noVVword", C4_UNIT, "write_status_column", S.C4_SHEETS,
                               sheets_args(C4_UNIT), ODIR))
    show(rows, resf, run_fresh("G8a_control_rows_in_order_noVVword", O.SHEETS_UNIT, "update_status_column",
                               O.sheets_code("update_status_column", False), O.sheet_args(O.SHEETS_UNIT), ODIR))


if __name__ == "__main__":
    main()
