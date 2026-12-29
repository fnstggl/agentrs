"""Packet V6: the arms of the other worker, judged as DESIGN_LINKED.md, points 1 to 11, says (whole recipients and all five kinds for rules that decide, replaced twins outside for questions about identity)
  bank_other.py PUBLIC PRIVATE THEIRS.npz OWN.npz LOCK.json"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import bank as PLAY                                                                          # noqa: E402
from swm2.v3cpu import bank as BK, pins, revise as RV                                        # noqa: E402

THEIRS = {"rough": "gpu, bank 0", "sharp": "gpu, bank 1"}
SETS = {"all rows": "all rows", "own rows": "fresh"}


def judged(pub, prv, theirs, own, weights):
    own = PLAY.blended(own, weights)
    names = [str(a) for z in (theirs, own) for a in z["arms"]]
    lp = np.concatenate([z["logp"].astype(np.float32) for z in (theirs, own)])
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    whole, L = BK.losses(pub, prv, lp, split=False), BK.losses(pub, prv, lp)["outside"]
    lots = {str(a): np.take_along_axis(np.asarray(n, float), np.argsort(prv["kind"], 1), 1) for a, n in zip(theirs["arms"], theirs["lots"])}
    at, rep = names.index, [BK.KINDS.index(q) for q in ("replaced A", "replaced B")]
    every = lambda a, b: RV.interval((whole[at(b)] - whole[at(a)]).mean(1))
    twins = lambda a, b: RV.interval((L[at(b)] - L[at(a)])[:, rep].mean(1))
    kinds = lambda a, b: {q: RV.interval((whole[at(b)] - whole[at(a)])[:, i]) for i, q in enumerate(BK.KINDS)}
    o = {"groups": whole.shape[1], "loss, all five recipients, all questions": {a: round(float(whole[i].mean()), 4) for i, a in enumerate(names)}, "lots": {a: round(float(v.mean()), 2) for a, v in lots.items() if v.max() > 0 and ("live" in a or "cheap" in a)}}
    for b, g in THEIRS.items():
        for s, t in SETS.items():
            n, m = (lambda a: f"{g}: {t}: {a}"), (lambda a: f"{b}, {s}: {a}")
            q = o[f"{b}, {s}"] = {"identity (replaced twins, outside)": {f"{x} over {y}": twins(n(x), n(y)) for x, y in (("choice", "donor's nodes"), ("choice", "crossed choice"), ("choice", "swapped identity"), ("choice", "trained blind selector"), ("always the likeliest edit", "choice"))},
                                  "deciding (all five, all questions)": {f"{x} over {y}": every(n(x), n(y)) for x, y in (("choice", "donor's nodes"), ("choice", "crossed choice"), ("choice", "swapped identity"), ("choice", "trained blind selector"), ("mixture", "choice"), ("mixture", "donor's nodes"), ("mixture", "trained blind selector"), ("always the likeliest edit", "choice"), ("always the likeliest edit", "mixture"))} | {"mixture over no operations": every(n("mixture"), f"{g}: no operations")},
                                  "always the likeliest edit over mixture, by kind": kinds(n("always the likeliest edit"), n("mixture")), "their mixture over mine, all": every(n("mixture"), m("mixture")), "their choice over mine, all": every(n("choice"), m("choice")),
                                  "own table put back gives the choice back": float(np.abs(lp[at(n("own table put back"))] - lp[at(n("choice"))])[np.isfinite(lp[at(n("choice"))])].max())}
            if b == "sharp":
                r = lambda a: f"gpu, bank 0: {t}: {a}"
                q["sharp bank over rough bank"] = {"mixture, all": every(n("mixture"), r("mixture")), "choice, all": every(n("choice"), r("choice")), "held choice over the rough choice, all": every(n("held choice"), r("choice")), "choice over held choice, all": every(n("choice"), n("held choice")),
                                                   "held choice over the rough choice, twins": twins(n("held choice"), r("choice")), "choice over held choice, twins": twins(n("choice"), n("held choice")), "donor's nodes, all": every(n("donor's nodes"), r("donor's nodes"))}
        P = lambda a: whole[at(f"{g}: {a}")] + RV.PRICE * lots[f"{g}: {a}"]
        o[f"{b}, buying, loss with price"] = {"live over cheap rule": RV.interval((P("cheap rule") - P("live")).mean(1)), "live over cheap rule, both with the mixture": RV.interval((P("cheap rule, mixture") - P("live, mixture")).mean(1)), "loss alone": every(f"{g}: live, mixture", f"{g}: cheap rule, mixture")}
    return o


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    load = lambda f: BK.opened(dict(np.load(f)))
    print(json.dumps({"read_with": receipt, "answers_sha256": [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in a[2:4]], **judged(load(a[0]), load(a[1]), load(a[2]), load(a[3]), json.load(open(a[4])))}, indent=1))
