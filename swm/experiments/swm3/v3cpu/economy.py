"""The whole bill in labels for experience with a kind of operation (secondary analysis of the registered answers of `makers1`, written after they were read): how many labels does a learner with P past problems of the kind need for the quality the
general learner reaches with 24 or 48 labels, and after how many new operations are the P x 24 past labels paid back?
economy.py PRIVATE FOLDER"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import kinds as KP                                                                           # noqa: E402
from swm2.v3cpu import pins, revise as RV                                                    # noqa: E402

OWN, GENERAL = {"maker, own 1024": 1024, "maker, own 256": 256, "maker, own 64": 64, "covariance, own 1024": 1024}, ("maker, mixed", "covariance, mixed")


def curves(prv, folder):
    y, L = prv["asked_y"], {}
    for i in range(len(y)):
        z = np.load(os.path.join(folder, f"kind.{i}.npz"))
        for a in (*OWN, *GENERAL):
            L.setdefault(a, []).append(KP.loss(z[a], y[i]).mean(-1))
    return {a: np.array(v) for a, v in L.items()}


def bill(L, boot=4000, seed=0):
    g, best = np.random.default_rng(seed), np.minimum(*(L[a] for a in GENERAL))              # the better general learner at each number of labels, kind by kind: hindsight in the rival's favour
    n, out = len(best), {}
    for at in (24, 48):
        j = KP.AT.index(at)
        for a, past in OWN.items():
            need = np.array([KP.needed(L[a][i], best[i, j]) for i in range(n)])
            need = np.where(np.isnan(need), at, np.minimum(need, at))                        # never there within 48 labels: counted as no saving
            save = at - need
            q = np.array([save[g.integers(0, n, n)].mean() for _ in range(boot)])
            back = past * KP.SEEN / np.maximum(1e-9, np.quantile(q, [.5, .975, .025]))
            out[f"{a}, quality of the better general learner at {at} labels"] = {"labels needed [mean, low, high]": [round(float(v), 1) for v in RV.interval(need)], "times fewer": round(at / float(need.mean()), 1), "kinds that never get there": int((save <= 0).sum()),
                                                                                "past labels": past * KP.SEEN, "new operations until paid back [estimate, low, high]": [round(float(v)) for v in back]}
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    print(json.dumps({"read_with": receipt, "note": "secondary, after the reading of makers1", **bill(curves(dict(np.load(a[0])), a[1]))}, indent=1).replace("\n   ", " "))
