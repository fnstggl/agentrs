"""Independent check of a claim "the state of the researcher chooses better computations" (R000035/F82), from public rows only, no code of the other worker.

A row is one problem under one condition:
  problem, source, part (real | known | new)   who is judged, from which source
  condition    own | donor (messages of another problem) | fixed (best ranking known from practice) | blind (rival trained without messages) | noprobe (rated before the probe, its cost given back) | any other name
  pool         identities of the candidates, the same list for every condition of the problem
  rating       forecast loss of every candidate, smaller is better
  chosen       the candidate that was refitted afresh
  loss         private loss of that refit at 32 rows; ``start``: key of its fresh starts, the same in every condition
  work         everything charged
  truth        optional: private loss of a refit of every candidate (diagnosis)

Two different things are kept apart: how well losses are forecast, and whether the ORDER of the candidates changes with the problem in a way that pays. For losses b(problem) + c(candidate) a perfect forecast is
worth nothing: every state chooses the same candidate."""
import numpy as np

NEED = ("problem", "source", "part", "condition", "pool", "rating", "chosen", "loss", "start", "work")


class Refused(ValueError):
    pass


def check(rows):
    by = {}
    for r in rows:
        if any(k not in r for k in NEED):
            raise Refused(f"a row lacks {[k for k in NEED if k not in r]}")
        if len(r["pool"]) != len(set(r["pool"])) or len(r["rating"]) != len(r["pool"]) or not np.isfinite(r["rating"]).all() or not np.isfinite(r["loss"]):
            raise Refused(f"{r['problem']} {r['condition']}: pool or numbers")
        best = min(r["rating"])
        if r["chosen"] not in [g for g, x in zip(r["pool"], r["rating"]) if x == best]:
            raise Refused(f"{r['problem']} {r['condition']}: the candidate that was refitted is not the one the ratings choose")
        if type(r["work"]) is not int or r["work"] <= 0:
            raise Refused("work is charged in positive whole units")
        if by.setdefault(r["problem"], {}).setdefault(r["condition"], r) is not r:
            raise Refused(f"{r['problem']} {r['condition']} twice")
    names = set().union(*(set(v) for v in by.values()))
    for p, v in by.items():
        if set(v) != names:
            raise Refused(f"{p}: conditions {sorted(names - set(v))} are missing")
        a = v[next(iter(v))]
        for r in v.values():
            if r["pool"] != a["pool"] or r["start"] != a["start"] or (r["source"], r["part"]) != (a["source"], a["part"]):
                raise Refused(f"{p}: the conditions do not share pool, fresh starts and source")
        same = {}
        for r in v.values():                                                                  # the same candidate from the same starts has one loss
            if abs(same.setdefault(r["chosen"], r["loss"]) - r["loss"]) > 1e-6:
                raise Refused(f"{p}: one candidate, two losses")
    return by, sorted(names)


def interval(d, source, rounds=4000):
    """Mean over sources (equal weight) and 95% interval over sources"""
    F = sorted(set(source))
    m = np.array([np.mean([x for x, s in zip(d, source) if s == f]) for f in F])
    b = m[np.random.default_rng(0).integers(0, len(F), (rounds, len(F)))].mean(1)
    return [round(float(m.mean()), 4), round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def judge(rows, margin=0.01):
    by, names = check(rows)
    if "own" not in names:
        raise Refused("nothing to judge: no condition own")
    out = {}
    for part in sorted({v["own"]["part"] for v in by.values()}):
        V = [v for v in by.values() if v["own"]["part"] == part]
        src = [v["own"]["source"] for v in V]
        L = {c: np.array([v[c]["loss"] for v in V]) for c in names}
        o = out[part] = {"problems": len(V), "sources": len(set(src)), "loss": {c: round(float(x.mean()), 4) for c, x in L.items()}, "work": {c: round(float(np.mean([v[c]["work"] for v in V]))) for c in names}}
        rivals = [c for c in names if c not in ("own", "donor")]
        o["own over"] = {c: interval(L[c] - L["own"], src) for c in names if c != "own"}
        o["share of problems where own chooses otherwise"] = {c: round(float(np.mean([v[c]["chosen"] != v["own"]["chosen"] for v in V])), 3) for c in names if c != "own"}
        rank = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
        if len({tuple(v["own"]["pool"]) for v in V}) == 1:
            R = np.array([rank(v["own"]["rating"]) for v in V])
            o["order of the candidates that is the same in every problem"] = round(float(R.mean(0).var() / max(R[0].var(), 1e-12)), 3)
        if all("truth" in v["own"] for v in V):
            fc = {}
            for c in names:
                a, t = [np.array(v[c]["rating"], float) for v in V], [np.array(v["own"]["truth"], float) for v in V]
                fc[c] = {"squared error": round(float(np.mean([np.mean((x - y) ** 2) for x, y in zip(a, t)])), 5), "after taking away the level of every problem": round(float(np.mean([np.mean((x - x.mean() - y + y.mean()) ** 2) for x, y in zip(a, t)])), 5),
                         "order within problems": round(float(np.mean([np.corrcoef(rank(x), rank(y))[0, 1] for x, y in zip(a, t)])), 3)}
            o["forecast"] = fc
            o["best possible choice over own"] = interval(L["own"] - np.array([min(v["own"]["truth"]) for v in V]), src)
        if rivals:
            s = max(rivals, key=lambda c: -o["own over"][c][0])                              # the strongest control is the one own gains least over
            q, h = o["own over"][s], o["own over"].get("donor")
            o["strongest control"] = s
            o["choice"] = "NOT TESTED" if h is None else "SUPPORTED" if q[0] >= margin and q[1] > 0 and h[1] > 0 else "UNSUPPORTED" if q[2] < margin or h[2] <= 0 else "INCONCLUSIVE"
    return out
