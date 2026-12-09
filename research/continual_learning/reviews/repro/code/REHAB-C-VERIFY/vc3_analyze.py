"""CAM-REHAB-VC3 analysis (reviewer code): recency-window planner controls vs VC1's mech / pknn / pridge / retrieval,
paired by task and seed; regime-averaged and per-regime normalised return; 95 % t-interval + sign-flip p.
usage: python vc3_analyze.py -> results/cam_rehab/VERIFY-C/CAM-REHAB-VC3/summary.json"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from vc_analyze import load, m, per_reg  # noqa: E402
from vc_common import OUT_ROOT, atomic_json, fmt_ci, signflip_p, t_ci  # noqa: E402


def main():
    D1, D3 = load("CAM-REHAB-VC1"), load("CAM-REHAB-VC3")
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tasks": {}}
    for task in ("recurring", "delayed"):
        A = {**D1.get(task, {}), **D3.get(task, {})}
        T = {"arms": {}, "contrasts": {}}
        for a in ("mech", "pknnw", "pridgew", "pknn", "pridge", "retrieval"):
            if a not in A:
                continue
            cells = A[a]
            regs = sorted(per_reg(next(iter(cells.values())), "ordinary"))
            T["arms"][a] = {"nr": t_ci([m(r, "ordinary") for r in cells.values()]),
                            **{rg: t_ci([per_reg(r, "ordinary")[rg] for r in cells.values()]) for rg in regs}}
        for a, b in (("mech", "pknnw"), ("mech", "pridgew"), ("pknnw", "pknn"), ("pridgew", "pridge"),
                     ("pknnw", "retrieval"), ("pridgew", "retrieval")):
            if a in A and b in A:
                s = sorted(set(A[a]) & set(A[b]))
                assert all(A[a][k]["sealed_hash"] == A[b][k]["sealed_hash"] for k in s)
                d = [m(A[a][k], "ordinary") - m(A[b][k], "ordinary") for k in s]
                regs = sorted(per_reg(A[a][s[0]], "ordinary"))
                T["contrasts"][f"{a}-{b}"] = {"nr": t_ci(d), "p": signflip_p(d), **{
                    rg: t_ci([per_reg(A[a][k], "ordinary")[rg] - per_reg(A[b][k], "ordinary")[rg] for k in s])
                    for rg in regs}}
        out["tasks"][task] = T
    atomic_json(os.path.join(OUT_ROOT, "CAM-REHAB-VC3", "summary.json"), out)
    for task, T in out["tasks"].items():
        print(f"## {task}")
        for a, v in T["arms"].items():
            print(f"  {a:10s} " + " | ".join(f"{k} {fmt_ci(c)}" for k, c in v.items()))
        for k, v in T["contrasts"].items():
            print(f"  {k:18s} nr {fmt_ci(v['nr'])} p={v['p']:.4f} | " +
                  " | ".join(f"{rg} {fmt_ci(c)}" for rg, c in v.items() if rg.startswith("r")))


if __name__ == "__main__":
    main()
