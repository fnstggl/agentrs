"""Cycle 8 check: does keeping cheaper equivalent programs per argument place shorten the search? Same memory, same tasks.

    python p8_alias.py --workers 2
"""
import argparse
import json
import math

import numpy as np

import p8common as C
from p8common import P8, RES, Stream
from p8_frozen import _G, B, state
from p8_rule import boot
from swm2.ws.data import TaskStore


def one(j):
    L, st, out = state(j["order"], "edges", 512), Stream(j["order"], _G["S"]), {}
    t = _G["S"].task(st.tids[j["pos"] - 1], with_alt=True)
    for n in (False, True):
        L.solver.aliases = n
        A = L.solve(t, B, verify=True)
        out["fix" if n else "current"] = [int(A.verified), A.evals if A.verified else B, round(A.cpu, 3)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    _G["S"] = TaskStore()
    rows = C.run_jobs(P8 / "alias.jsonl", [{"order": o, "pos": p} for p in range(513, 1072, 2) for o in ("L1_main", "L1_shuf")], one, a.workers)
    fam = {o: Stream(o).fam for o in ("L1_main", "L1_shuf")}
    cl = {(r["order"], r["pos"]): fam[r["order"]][r["pos"] - 1] for r in rows}
    out = {n: {"verified": sum(r[n][0] for r in rows), "within": {b: sum(r[n][0] and r[n][1] <= b for r in rows) for b in (100, 500, 1000, 2500)}, "cpu s": round(sum(r[n][2] for r in rows))} for n in ("current", "fix")}
    out["log2 evals, fix - current"] = boot({(r["order"], r["pos"]): math.log2(r["fix"][1] / r["current"][1]) for r in rows}, cl)
    out["verified, fix - current"] = C.paired({(r["order"], r["pos"]): r["fix"][0] for r in rows}, {(r["order"], r["pos"]): r["current"][0] for r in rows}, cl)
    print(json.dumps(out, indent=1))
    (RES / "alias_check.json").write_text(json.dumps(out, indent=1))
