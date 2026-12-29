"""What of the state after eight rows is needed to use the next 24 (R000050/F97)? V49, V62 and V70 compared carrying the state with computing it again from the same rows: equal by construction if both work, and no price of
erasing anything. Here the state is made once from eight rows, copied, and one part of the copy is put back to its beginning. All arms then get the same 24 rows and the same number of revisions, and keep the raw rows.

  carry             everything stays                          memory            the recurrent memory h is put back
  beliefs           the weights of the hypotheses are put back both              h and weights are put back
  form              scales and shares of the hypotheses are put back, h and weights stay
  all               the whole state is put back; the rows stay                   all and the rows   the first eight rows are taken away too
  rebuilt           the whole course again, 8, 16, 32          at once, r        all 32 rows at once, r revisions; r is chosen on practice problems

  resets.py run OUT.jsonl     resets.py read OUT.jsonl"""
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import lives as LI                                                           # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402
from swm2.v3cpu import practice as PR                                                        # noqa: E402
from swm2.v3cpu import relations as RE                                                       # noqa: E402
from swm2.v3cpu import revise as RV                                                          # noqa: E402

FORM = ("a", "s", "l", "part", "noise")
WAYS = {"carry": (), "memory": ("h",), "beliefs": ("logw",), "both": ("h", "logw"), "form": FORM, "all": (*FORM, "h", "logw")}
ROUNDS = (2, 4, 6, 8, 12, 18, 24)


@torch.no_grad()
def course(m, X, y, k, Xq, f, old, skip=0, cuts=(16, 32)):
    """On from the state f that has seen ``old`` rows"""
    for c in cuts:
        R = m.rows(X[:, skip:old], y[:, skip:old], k) if old > skip else None
        if R is not None:
            lp = m.forecast(f, R, X[:, old:c])
            s = torch.gather(lp, 3, y[:, None, old:c, None].expand(-1, m.K, -1, 1))[..., 0].sum(2)
            f = dict(f, logw=torch.log_softmax(f["logw"] + m.tau.exp() * s, 1))
        R = m.rows(X[:, skip:c], y[:, skip:c], k)
        for t in range(m.again):
            f = m.revise(f, R, True, None, t)
        old = c
    return torch.logsumexp(m.forecast(f, R, Xq) + f["logw"][:, :, None, None], 1)


@torch.no_grad()
def arms(m, ep):
    X, y, k, Xq = ep["X"][:, :32], ep["y"][:, :32], ep["k"], ep["Xq"]
    loss = lambda lp: (-RE.right(lp, ep["yq"]).mean(1)).tolist()
    zero = m.start(len(X))
    f, R = m.start(len(X)), m.rows(X[:, :8], y[:, :8], k)
    for t in range(m.first):
        f = m.revise(f, R, True, None, t)
    out = {"eight rows": loss(torch.logsumexp(m.forecast(f, R, Xq) + f["logw"][:, :, None, None], 1))}
    for w, parts in WAYS.items():
        out[w] = loss(course(m, X, y, k, Xq, dict(f, **{q: zero[q] for q in parts}), 8))
    out["all and the rows"] = loss(course(m, X, y, k, Xq, dict(zero), 8, skip=8))
    out["rebuilt"] = loss(m.acquire(X, y, k, (8, 16, 32), Xq, False)[0][-1][0])
    f, R = m.start(len(X)), m.rows(X, y, k)
    for t in range(max(ROUNDS)):
        f = m.revise(f, R, True, None, min(t, m.first - 1))
        if t + 1 in ROUNDS:
            out[f"at once, {t + 1}"] = loss(torch.logsumexp(m.forecast(f, R, Xq) + f["logw"][:, :, None, None], 1))
    return out


def run(out):
    B = 64
    with open(out, "a") as h:
        for part, fams, split in (("practice", E.TRAIN_FAM, "train"), ("test", E.HELD_FAM, "held")):
            for kind in ("tables", "mechanisms", "made with operations"):
                key = ("resets", 1, part, kind)
                P = LI.real_life(key, B, 1, split)[0] if kind == "tables" else LI.life(key, B, 1, fams=fams, **(dict(steps=1) if kind != "mechanisms" else {}))[0]
                for s in (1, 2, 3, 4):
                    h.write(json.dumps(dict(part=part, kind=kind, seed=s, loss=arms(PR.load(f"rel.learned.{s}", True), P[0]))) + "\n")
                    h.flush()


def read(f):
    from scipy import stats
    R = [json.loads(l) for l in open(f)]
    c = lambda part, kind, a: np.array([r["loss"][a] for r in R if r["part"] == part and r["kind"] == kind])        # [seeds, problems]
    kinds = ("tables", "mechanisms", "made with operations")
    best = min((a for a in R[0]["loss"] if a.startswith("at once")), key=lambda a: np.mean([c("practice", q, a) for q in kinds]))

    def price(a, b, q):
        d = c("test", q, a) - c("test", q, b)
        u, v = RV.interval(d.mean(0)), d.mean(1)
        h = stats.t.ppf(.975, 3) * v.std(ddof=1) / 2
        return {"problems": u, "trainings": [round(float(v.mean() - h), 4), round(float(v.mean() + h), 4)]}
    A = [a for a in R[0]["loss"] if not a.startswith("at once")] + [best]
    return {"chosen on practice": best, "loss at 32 rows": {q: {a: round(float(c("test", q, a).mean()), 4) for a in A} for q in kinds},
            "loss added by the change, against carrying": {a: {q: price(a, "carry", q) for q in kinds} for a in A if a not in ("carry", "eight rows")}, "gain of 24 rows with everything carried": {q: price("eight rows", "carry", q) for q in kinds}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    run(sys.argv[2]) if sys.argv[1] == "run" else print(json.dumps({"read_with": receipt, **read(sys.argv[2])}, indent=1))
