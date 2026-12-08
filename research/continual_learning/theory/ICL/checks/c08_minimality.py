"""C08 - Minimality of the ICL knowledge representation (ICL_PAPER_NOTES Sec. 3.2, Thm P1).

Finite hypothesis space W = {0..n-1}; every non-empty subset is a possible arg-min set of some task. After a history,
the ICL set K is some non-empty subset. A point-valued learner that must never forget under the promise of
Assumption 1 can merge two histories into one memory state iff their K's are comparable (chain); hence the minimal
number of memory states is the minimum chain cover of the Boolean lattice minus the empty set = C(n, floor(n/2))
(Dilworth / Sperner). If the learner must ALSO detect violations of Assumption 1, every K needs its own state
(2^n - 1). Verified here by brute force over all continuation sequences of length <= 3.
"""
import sys
import itertools
from math import comb
from _common import report, summary


def subsets(n):
    return [frozenset(c) for r in range(1, n + 1) for c in itertools.combinations(range(n), r)]


def chain_rule_valid(cls, Gs, depth):
    """Learner memory = the family of possible K's (a set of sets). Output: smallest-first rule: a point of the
    smallest member whose intersection with all continuation sets so far is non-empty. Valid iff for every
    continuation sequence the output lies in every member's intersection that is non-empty (A1 holds for it)."""
    def rec(fam, d):
        live = [K for K in fam if K]
        if not live:
            return True
        live.sort(key=len)
        out = min(live[0])                       # deterministic point of the smallest live member
        if any(out not in K for K in live):
            return False
        if d == 0:
            return True
        return all(rec([K & G for K in live], d - 1) for G in Gs)
    return all(rec([K & G for K in cls], depth - 1) for G in Gs)


def any_rule_valid_pair(K1, K2, Gs):
    """Is there ANY common output for every 1-step continuation G (with A1 holding for both)?"""
    for G in Gs:
        a, b = K1 & G, K2 & G
        if a and b and not (a & b):
            return False
    return True


def min_chain_cover(F):
    """Dilworth: min chain partition = |F| - maximum matching in the strict-comparability bipartite graph."""
    idx = {s: i for i, s in enumerate(F)}
    adj = {i: [idx[t] for t in F if s < t] for s, i in idx.items()}
    match = {}

    def try_aug(u, seen):
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match or try_aug(match[v], seen):
                match[v] = u
                return True
        return False
    m = sum(try_aug(u, set()) for u in adj)
    return len(F) - m


for n in (3, 4):
    F = subsets(n)
    Gs = F
    incomparable_ok = all(not any_rule_valid_pair(K1, K2, Gs) for K1, K2 in itertools.combinations(F, 2) if not (K1 <= K2 or K2 <= K1))
    comparable_ok = all(chain_rule_valid([K1, K2], Gs, 3) for K1, K2 in itertools.combinations(F, 2) if (K1 <= K2 or K2 <= K1))
    longest = max((list(c) for r in range(1, n + 1) for c in itertools.combinations(sorted(F, key=len), r)
                   if all(a < b for a, b in zip(c, c[1:]))), key=len)
    chain_ok = chain_rule_valid(longest, Gs, 3)
    mcc = min_chain_cover(F)
    report(f"C08 n={n}: incomparable K pairs can never share a memory state (1-step continuation)", incomparable_ok, "True", incomparable_ok)
    report(f"C08 n={n}: comparable pairs / a maximal chain of length {len(longest)} can (smallest-first rule, all continuations of length<=3)",
           f"{comparable_ok} / {chain_ok}", "True / True", comparable_ok and chain_ok)
    report(f"C08 n={n}: minimal #memory states without / with violation detection", f"{mcc} / {len(F)}",
           f"C(n,n/2)={comb(n, n // 2)} / 2^n-1={2 ** n - 1}", mcc == comb(n, n // 2))
sys.exit(summary("c08_minimality"))
