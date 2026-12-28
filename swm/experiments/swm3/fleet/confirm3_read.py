"""What the frozen report of the third look does not say (R000022/F64, written while the look ran and before a number of it was read). The frozen code and its output stay as they are. For every
claim three parts are given apart, per unit: the raw gain, the gain when no training may count as worse than its start (losses capped at 1), and the excess above 1, which is raw minus capped.
Flagged is every claim that is SUPPORTED raw while its capped verdict is not: its margin rests on trainings that end worse than they started. That is a statement about where the number comes
from, not about causes. Nothing is judged here.          python confirm3_read.py r3"""
import json
import os
import sys

import confirm as V
import confirm3 as W
import numpy as np


def parts(L):
    """``L`` {condition: {arm: [units, problems]}} -> {claim: raw, capped, excess, flag}."""
    out = {}
    for k, (c, a, b) in W.CLAIMS.items():
        x, y = np.asarray(L[c][a], float), np.asarray(L[c][b], float)
        raw, cap = (x - y).mean(1), (np.minimum(x, 1) - np.minimum(y, 1)).mean(1)
        r, q = W.test(raw), W.test(cap)
        out[k] = {"raw": r, "capped at the start": q, "excess above the start": W.test(raw - cap), "problems above the start": {a: round(float((x > 1).mean()), 4), b: round(float((y > 1).mean()), 4)},
                  "flag": "" if r["verdict"] != "SUPPORTED" or q["verdict"] == "SUPPORTED" else f"SUPPORTED raw, {q['verdict']} when capped: the registered margin rests on trainings that end worse than they started"}
    return out


if __name__ == "__main__":
    n = sys.argv[1]
    d, v = json.load(open(f"{V.RUNS}/confirm_{n}.json")), json.load(open(f"{V.RUNS}/verdict_confirm_{n}.json"))
    out = parts(d["loss"])
    for k, x in out.items():
        if any(x["raw"][i] != v["claims"][k][i] for i in ("verdict", "mean", "low", "high")) or any(x["capped at the start"][i] != v["claims"][k]["bad endings capped at the start"][i] for i in ("verdict", "mean")):
            raise SystemExit(f"{k}: not the numbers of the frozen report")
    print(json.dumps(out, indent=1, default=lambda x: x.item()))
    json.dump(out, open(os.path.join(V.RUNS, f"verdict_confirm_{n}_parts.json"), "w"), indent=1, default=lambda x: x.item())
