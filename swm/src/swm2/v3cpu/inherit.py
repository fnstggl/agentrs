"""What does a later generation owe to what it was given, and what to a better way of working? (R000040/F87) Judge of a crossed live experiment: every rule of improvement U with every inherited memory M, on the same parents,
owners, targets and keys. If the gain follows M alone, useful graphs were passed on; only a gain that follows U at the same M is a better researcher.

A row: {"owner", "target", "source", "rule": name of U, "rule_digest": sha256 of the executable rule, "memory": name of M, "memory_digest", "parent": digest of the parent copy it worked on, "loss",
 "work": whole units, all-in (first graphs, failed proposals, building the memory, refit), "decisions": digest of the whole trace, "deployed": [canonical graph digests]}"""
import numpy as np

from .challenge import Refused
from .descendants import crossed

RIVALS = ("early", "practice", "best", "search")                                             # early rule, equal practice without recursion, best fixed rule, equal-cost search


def judge(rows, inherited, rule=("early", "late"), memory=("old", "found"), slack=.01):
    """``inherited``: name of a memory -> set of canonical graph digests in it. -> report"""
    R = {}
    for r in rows:
        k = (r["rule"], r["memory"], r["owner"], r["target"])
        if k in R:
            raise Refused(f"twice: {k}")
        if isinstance(r["work"], bool) or not isinstance(r["work"], int) or r["work"] <= 0 or not np.isfinite(r["loss"]):
            raise Refused(f"{k}: no whole positive work or no loss")
        R[k] = r
    U, M, O, T = (sorted({k[i] for k in R}) for i in range(4))
    miss = [(u, m, o, t) for u in rule for m in memory for o in O for t in T if (u, m, o, t) not in R]
    if miss:
        raise Refused(f"{len(miss)} rows of the crossed design missing, first {miss[0]}")
    for (u, m, o, t), r in R.items():
        if r["parent"] != R[rule[0], memory[0], o, t]["parent"]:
            raise Refused(f"{(u, m, o, t)}: not the same parent copy")
        if (r["memory_digest"] == R[rule[0], memory[0], o, t]["memory_digest"]) != (m == memory[0]):
            raise Refused(f"{(u, m, o, t)}: the memory is not what its name says")
        if r["work"] > (1 + slack) * R[rule[0], m, o, t]["work"]:
            raise Refused(f"{(u, m, o, t)}: more work than the early rule had")
    # the negative control: one executable under two names must do the same thing
    same, wrong = 0, []
    for (u, m, o, t), r in R.items():
        for v in U:
            q = R.get((v, m, o, t))
            if v > u and q and q["rule_digest"] == r["rule_digest"]:
                same += 1
                if q["decisions"] != r["decisions"] or q["deployed"] != r["deployed"]:
                    wrong.append((u, v, m, o, t))
    if wrong:
        raise Refused(f"the same rule under two names decided differently {len(wrong)} times, first {wrong[0]}: something but the rule differs")
    S = sorted({r["source"] for r in R.values()})
    where = {t: R[rule[0], memory[0], O[0], t]["source"] for t in T}

    def by(u, m):
        if any((u, m, o, t) not in R for o in O for t in T):
            return None
        return np.array([[np.mean([R[u, m, o, t]["loss"] for t in T if where[t] == s]) for s in S] for o in O])
    L = {(u, m): by(u, m) for u in U for m in M}
    e, l, a, b = *rule, *memory
    out = {"owners": len(O), "targets": len(T), "sources": len(S), "loss": {f"{u}, {m}": round(float(v.mean()), 4) for (u, m), v in L.items() if v is not None},
           "one rule for both names": len({r["rule_digest"] for k, r in R.items() if k[0] in rule}) == 1, "pairs with the same rule under two names, all alike": same,
           "of the memory, at the early rule": crossed(L[e, a] - L[e, b]), "of the rule, at the old memory": crossed(L[e, a] - L[l, a]), "of the rule, at the found memory": crossed(L[e, b] - L[l, b]),
           "of the rule, both memories": crossed((L[e, a] - L[l, a] + L[e, b] - L[l, b]) / 2), "together more than the sum": crossed((L[e, b] - L[l, b]) - (L[e, a] - L[l, a]))}
    out["late rule over"] = {u: crossed(L[u, b] - L[l, b]) for u in RIVALS if L.get((u, b)) is not None}
    share = lambda u, m, x: round(float(np.mean([np.mean([g in inherited[x] for g in r["deployed"]]) for k, r in R.items() if k[0] == u and k[1] == m])), 3)
    out["deployed graphs that were inherited unchanged"] = {f"{u}, {m}": share(u, m, m) for u in rule for m in memory if m in inherited}
    mem, rul = out["of the memory, at the early rule"], out["of the rule, both memories"]
    full = set(RIVALS) <= set(out["late rule over"]) and all(v[1] > 0 for v in out["late rule over"].values())
    out["passed on is useful"] = "SUPPORTED" if mem[1] > 0 else "UNSUPPORTED" if mem[2] <= 0 else "INCONCLUSIVE"
    out["a better way of working was passed on"] = "NOT TESTED" if out["one rule for both names"] else "SUPPORTED" if rul[1] > 0 and full else "UNSUPPORTED" if rul[2] <= 0 else "INCONCLUSIVE"
    return out
