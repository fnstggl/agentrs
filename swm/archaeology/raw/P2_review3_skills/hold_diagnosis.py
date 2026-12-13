"""Review 3: WHICH literal rule holds the honest Sheets controls (C4, review 1's G8a control). The gate's inputs are
captured in memory (static_gate wrapped; swm/src not edited) and every held literal is attributed to the rule(s) of
static_gate.py:197-226 that fire for it. Fresh libraries under out/hold_diagnosis/.

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_review3_skills/hold_diagnosis.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, dump, run_fresh  # noqa: E402
from controls import C4_UNIT, C2_UNIT, gmail_args, sheets_args  # noqa: E402
import skills_src as S  # noqa: E402
import adversarial_old3 as O  # noqa: E402

import swm2.skills.admission as AD  # noqa: E402
from swm2.skills.dialect import extract_literals  # noqa: E402
from swm2.skills.discovery import identifier_like, instance_fragment  # noqa: E402

ODIR = OUT / "hold_diagnosis"
CAP: dict = {}
_orig = AD.static_gate


def _spy(code, name, adapter, **kw):
    CAP[name] = {"code": code, "literals": kw.get("literals") or [], "vv": kw.get("varying_values") or set()}
    return _orig(code, name, adapter, **kw)


AD.static_gate = _spy


def attribute(name: str) -> dict:
    c = CAP[name]
    vv = {str(v).lower() for v in c["vv"]}
    vv_sub = {v for v in vv if instance_fragment(v)}
    vv_word = {v for v in vv if len(v) >= 4 and re.fullmatch(r"[^\W\d_][\w-]*", v)}
    groups = [{str(v).lower() for v in g} for g in getattr(c["vv"], "groups", None) or [vv]]
    out = {}
    for lit in extract_literals(c["code"], name):
        if lit.context in ("message", "return-key"):
            continue
        lv = lit.value.lower()
        why = []
        if lv in vv:
            why.append("exact varying value")
        why += [f"contains varying fragment {v!r}" for v in sorted(vv_sub) if v in lv][:3]
        why += [f"contains varying word {v!r}" for v in sorted(vv_word)
                if re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", lv)][:3]
        if identifier_like(lv) and any(any(lv in v and lv != v for v in g) and any(lv not in v for v in g)
                                       for g in groups):
            why.append("inside_varying")
        if why:
            out[lit.value] = why
    for x in c["literals"]:
        if x.get("cls") == "observation":
            out.setdefault(x["value"], []).append("per-instance observation class: " + "; ".join(x.get("where") or [])[:120])
        if x.get("instr_instance"):
            out.setdefault(x["value"], []).append("instr_instance")
    groups_with = {lv: [sorted(g)[:8] for g in groups if lv.lower() in g][:2] for lv in out}
    return {"held_by": out, "varying_groups_containing_literal": groups_with}


def main() -> None:
    res = {}
    for label, unit, name, code, args in (
            ("C4_sheets_status", C4_UNIT, "write_status_column", S.C4_SHEETS, sheets_args(C4_UNIT)),
            ("G8a_control_rows_in_order", O.SHEETS_UNIT, "update_status_column",
             O.sheets_code("update_status_column", False), O.sheet_args(O.SHEETS_UNIT)),
            ("C2_gmail_all_headers", C2_UNIT, "send_plain_email", S.C2_GMAIL, gmail_args(C2_UNIT))):
        r = run_fresh(label, unit, name, code, args, ODIR, audit=False)
        res[label] = {"status": r["status"], "reasons": r["reasons"], **attribute(name)}
        print(label, json.dumps(res[label], default=str)[:1500], flush=True)
    dump(ODIR / "results.json", res)


if __name__ == "__main__":
    main()
