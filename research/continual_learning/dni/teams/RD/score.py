"""Build DNI scorecards from runs/*.json and (optionally) record them. Usage: python score.py [--record]"""
import glob, json, os, sys
import numpy as np
from rdlib import HERE, ROOT
from dni.lab.scorecard import scorecard


def card_e1(o, head):
    acc = o["acc"][head]
    R = len(acc)
    A = np.full((R, 10), np.nan)
    for r in range(R):
        for t in range(8):
            if acc[r][t] is not None:
                A[r, t] = acc[r][t]
        A[r, 8] = o["probe"][r] if o["probe"][r] is not None else np.nan
        A[r, 9] = o["probe10"][r] if o["probe10"][r] is not None else np.nan
    init = np.full(10, np.nan); init[8], init[9] = A[0, 8], A[0, 9]
    ar = o.get("arch", {})
    c = scorecard(A, list(range(1, 9)) + [-1, -1], initial=init, heldout=[8, 9], **ar)
    c["intelligence"]["heldout_probe_full_by_row"] = A[:, 8].tolist()
    c["intelligence"]["heldout_probe_10shot_by_row"] = A[:, 9].tolist()
    c["intelligence"]["heldout_probe_full_gain_over_init"] = float(A[-1, 8] - A[0, 8])
    c["intelligence"]["heldout_probe_10shot_gain_over_init"] = float(A[-1, 9] - A[0, 9])
    if o.get("family_probe") and o["family_probe"][1] is not None:
        c["intelligence"]["per_family_probe"] = o["family_probe"]
    return c, A


def summary(o, head):
    c, A = card_e1(o, head)
    r = c["retention"]
    return (f"{o['arm']:<11} s{o['seed']} {head:<6} final {r['final_avg']:.3f} acq {c['learning']['acquisition']:.3f} "
            f"forg {r['avg_forgetting']:.3f} worst {r['worst_forgetting']:.3f} | probe {A[0,8]:.3f}->{A[-1,8]:.3f} "
            f"p10 {A[0,9]:.3f}->{A[-1,9]:.3f}")


if __name__ == "__main__":
    for f in sorted(glob.glob(os.path.join(HERE, "runs", "e1_*.json"))):
        o = json.load(open(f))
        for h in o["acc"]:
            print(summary(o, h))
