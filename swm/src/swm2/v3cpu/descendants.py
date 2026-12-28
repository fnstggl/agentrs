"""Do later generations of a researcher do better research? (R000039/F86) Judge of a live test, and a check that nothing unpaid leaks into it. Public: nothing here depends on private answers but the losses, which the CPU
worker computes itself from forecasts (``losses``).

A row: one target worked on by one arm of one owner (an owner is a lineage with its own histories).
  {"owner", "target", "source" (mechanism of the target), "memory": "matched"|"empty", "arm", "loss", "work" (whole units, all-in: first graphs, failed proposals, decisions, refit), "parent": digest of the parent the arm was
   built on, "decider": digest}
Arms: late (built by the late improver), early (by the early one), fixed (the best decider so far, fixed), practice (as much practice without recursion), blind (told nothing of outcomes), evolution (equal-cost search),
restored (late, with the early mechanism put back)."""
import hashlib
import json

import numpy as np

from . import transfer as TR
from .challenge import C, Refused, digest

ARMS = ("late", "early", "fixed", "practice", "blind", "evolution", "restored")
RIVALS = ("early", "fixed", "practice", "evolution")


def crossed(d):
    """d [owners, targets of equal weight] -> mean and 95% interval, owners and targets both drawn from many (Student's t, Satterthwaite)"""
    from scipy import stats
    w, s = d.shape
    if w < 2 or s < 2:
        raise Refused("one owner or one target says nothing about others")
    a, b, g = d.mean(1), d.mean(0), d.mean()
    mw, ms, mr = s * ((a - g) ** 2).sum() / (w - 1), w * ((b - g) ** 2).sum() / (s - 1), ((d - a[:, None] - b[None] + g) ** 2).sum() / ((w - 1) * (s - 1))
    v = mw + ms - mr
    if v > max(mw, ms):
        df = v * v / (mw ** 2 / (w - 1) + ms ** 2 / (s - 1) + mr ** 2 / ((w - 1) * (s - 1)))
    else:
        v, df = (mw, w - 1) if mw >= ms else (ms, s - 1)
    h = float(stats.t.ppf(.975, max(df, 1)) * np.sqrt(v / (w * s)))
    return [round(float(g), 4), round(float(g) - h, 4), round(float(g) + h, 4)]


def judge(rows, slack=.001):
    """-> report. Targets of one source are averaged first: sources are what a claim is about"""
    out = {}
    for mem in sorted({r["memory"] for r in rows}):
        R = {}
        for r in rows:
            if r["memory"] != mem:
                continue
            k = (r["arm"], r["owner"], r["target"])
            if k in R:
                raise Refused(f"twice: {k}")
            if isinstance(r["work"], bool) or not isinstance(r["work"], int) or r["work"] <= 0:
                raise Refused(f"{k}: work is charged in positive whole units")
            if not np.isfinite(r["loss"]):
                raise Refused(f"{k}: no loss")
            R[k] = r
        O, T = sorted({k[1] for k in R}), sorted({k[2] for k in R})
        miss = [(a, o, t) for a in ARMS for o in O for t in T if (a, o, t) not in R]
        if miss:
            raise Refused(f"{mem}: {len(miss)} rows missing, first {miss[0]}")
        for o in O:
            if len({R[a, o, t]["parent"] for a in ("late", "early", "restored") for t in T}) != 1:
                raise Refused(f"owner {o}: late, early and restored were not built on the same parent")
            if R["late", o, T[0]]["decider"] == R["early", o, T[0]]["decider"]:
                raise Refused(f"owner {o}: late and early have the same decider, nothing is compared")
        cap = max(R[a, o, t]["work"] for a in ("early", "practice", "evolution") for o in O for t in T)
        over = [(o, t) for o in O for t in T if R["late", o, t]["work"] > (1 + slack) * max(R[a, o, t]["work"] for a in ("early", "evolution"))]
        if over:
            raise Refused(f"late had more work than its rivals on {len(over)} targets")
        S = sorted({R["late", O[0], t]["source"] for t in T})
        by = lambda a: np.array([[np.mean([R[a, o, t]["loss"] for t in T if R["late", O[0], t]["source"] == s]) for s in S] for o in O])
        L = {a: by(a) for a in ARMS}
        gain = {a: crossed(L[a] - L["late"]) for a in ARMS if a != "late"}
        ok = all(gain[a][1] > 0 for a in RIVALS) and gain["restored"][1] > 0
        no = any(gain[a][2] <= 0 for a in RIVALS) or gain["restored"][2] <= 0
        out[mem] = {"owners": len(O), "targets": len(T), "sources": len(S), "loss": {a: round(float(v.mean()), 4) for a, v in L.items()}, "late over": gain, "largest work of a rival": cap,
                    "late descendant is a better researcher": "SUPPORTED" if ok else "UNSUPPORTED" if no else "INCONCLUSIVE", "reads outcomes (over blind)": "SUPPORTED" if gain["blind"][1] > 0 else "UNSUPPORTED" if gain["blind"][2] <= 0 else "INCONCLUSIVE"}
    return out


def fingerprint(x):
    if isinstance(x, np.ndarray):
        return hashlib.sha256(json.dumps([str(x.dtype), x.shape]).encode() + np.ascontiguousarray(x).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def skipped(run, outcomes, best=0.0):
    """The falsifier of F86. ``run(outcome) -> trace`` works on one target; ``outcome(child)`` gives the result of a child and is what a payment buys. Trace: list of rounds {"offered": [child, ..], "paid": [child, ..], "input": what the decision saw}, and at the end {"deployed": ..}. Every child that was offered and not paid gets the best possible outcome; nothing
    the researcher sees, chooses or deploys may change -> report"""
    seen = []

    def honest(c):
        seen.append(c)
        return outcomes(c)
    a = run(honest)
    paid = {c for r in a if "paid" in r for c in r["paid"]}
    offered = {c for r in a if "offered" in r for c in r["offered"]}
    lost = offered - paid
    if not lost:
        raise Refused("every offered child was paid for: nothing to test")
    b = run(lambda c: best if c in lost else outcomes(c))
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if fingerprint(x) != fingerprint(y)), None if len(a) == len(b) else min(len(a), len(b)))
    peeked = sorted(set(seen) - paid)
    return {"skipped children": len(lost), "identical": first is None, "first round that differs": first, "outcomes read without payment": len(peeked), "passes": first is None and not peeked}


# ---------------------------------------------------------------- targets nobody has seen
def targets(mechanism, key, n=54):
    """``n`` problems of 2048 rows: seeds and answers for the researcher, answers to 256 queries each and the family for the judge (``transfer.inputs`` makes the rows)"""
    r = np.random.default_rng(np.frombuffer(hashlib.sha256(key).digest(), np.uint32))
    P = []
    for i in range(n):
        f, s, draw = mechanism(r, i)
        k = 2 + (i // 9 + i) % (C - 1)
        seed, y, yq = TR.problem(r, draw(r), k, TR.ROWS)
        P.append((dict(seed=seed, k=k, y=y), dict(yq=yq, family=f)))
    P = [P[i] for i in r.permutation(n)]
    return tuple({k: np.stack([p[j][k] for p in P]) for k in P[0][j]} for j in (0, 1))


def losses(pub, private, answers):
    """``answers``: "digest"; "logp" [rows, 256, C]; and per row "target", "owner", "arm", "memory", "work", "parent", "decider" -> rows for ``judge``"""
    if answers.get("digest") != digest(pub):
        raise Refused("answers to other rows")
    t = np.asarray(answers["target"])
    l = TR._loss(answers["logp"], private["yq"][t], pub["k"][t], "forecasts")
    plain = lambda v: v.item() if hasattr(v, "item") else v
    return [dict(target=int(t[i]), source=str(private["family"][t[i]]), loss=float(l[i]), **{q: plain(answers[q][i]) for q in ("owner", "arm", "memory", "work", "parent", "decider")}) for i in range(len(t))]
