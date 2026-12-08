"""Independent-reproduction index (reviews/repro/*_INDEX.md, written by REPRO-1/REPRO-2).

The INDEX format is not fixed yet. This adapter reads every markdown table in each INDEX file and keeps rows whose
header contains a verdict-like column ("verdict", "status", "result", "sign-off"). Classification of a verdict cell
(declared rule): contains "not reproduc" / "fail" / "refut" -> not reproduced; contains "partial" -> partial;
contains "reproduc" / "confirm" / "pass" -> reproduced; otherwise unclassified. Cells are shown verbatim.
"""
from __future__ import annotations

import glob
import os
import re

VERDICT_COLS = ("verdict", "status", "result", "sign-off", "signoff", "outcome")


def classify(cell: str) -> str:
    c = cell.lower()
    if re.search(r"not\s+reproduc|fail|refut|did not", c):
        return "not reproduced"
    if "partial" in c:
        return "partial"
    if re.search(r"reproduc|confirm|pass", c):
        return "reproduced"
    return "unclassified"


def load(coll, reg) -> None:
    for p in sorted(glob.glob(os.path.join(coll.root, "reviews/repro/*_INDEX.md"))):
        rel = os.path.relpath(p, coll.root)
        coll.repro_files.append(reg.src(rel))
        header = None
        for line in reg.text(rel).splitlines():
            s = line.strip()
            if not s.startswith("|"):
                header = None
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if header is None:
                header = [c.lower() for c in cells]
                continue
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            vi = next((i for i, h in enumerate(header) if any(v in h for v in VERDICT_COLS)), None)
            if vi is None or vi >= len(cells):
                continue
            coll.repro.append({"file": rel, "cells": cells, "header": header, "verdict": cells[vi],
                               "class": classify(cells[vi])})
