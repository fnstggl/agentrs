"""T2-TAPE variant "newfirst" (K-D stress test of the curriculum; D's generator is imported, never modified).

D's `_structure` guarantees that every latent primitive is trained next to a shown one and every late primitive
appears as (known, late) — i.e. each unknown first shows up as the LAST step after known steps, which is exactly
EGL's level-0 growth form (prefix + NEW, exact table screen; used by 40/40 accepted growth events in D's calib runs).
This variant keeps everything else (primitives, held-out groups, sizes, ctx codes, tapes) and changes only WHERE the
unknown primitives sit in TRAINED programs: latent and late primitives appear only in the FIRST position of every
trained program that contains them (they are still identifiable in principle: the rest of the program is made of
primitives that are learnable alone or earlier).

Usage: make(cfg, seed) -> Episode, same API as t2tape.make.
"""
from __future__ import annotations

import itertools

import numpy as np

from dni.teams.D.tier2 import t2tape as T2


def _structure_newfirst(cfg, rs):
    nb, nl, nlate = cfg["n_base"], cfg["n_latent"], cfg["n_late"]
    base = list(range(nb))
    shown, latent = base[:nb - nl], base[nb - nl:]
    late = list(range(nb, nb + nlate))
    unknown = set(latent) | set(late)
    ok_pos = lambda prog: all(p not in unknown for p in prog[1:])          # noqa: E731  unknowns only first
    d1 = [(p,) for p in shown]
    pairs = [(a, b) for a in base for b in base if a != b]
    for _ in range(100000):
        cand = [q for q in pairs if ok_pos(q)]
        idx = rs.choice(len(cand), cfg["n_d2"], replace=False)
        d2 = [cand[i] for i in idx]
        cnt = {p: sum(p in q for q in d2) for p in base}
        ok = all(cnt[p] >= 2 for p in base)
        for l in latent:
            ok &= any(q[0] == l and q[1] in shown for q in d2)
        if ok:
            break
    else:
        raise RuntimeError("could not draw depth-2 programs")
    rest2 = [q for q in pairs if q not in d2]
    rev = [q for q in rest2 if (q[1], q[0]) in d2]
    oth = [q for q in rest2 if (q[1], q[0]) not in d2]
    nrev = min(len(rev), cfg["n_h2"] // 2)
    h2 = [rev[i] for i in rs.choice(len(rev), nrev, replace=False)] if nrev else []
    h2 += [oth[i] for i in rs.choice(len(oth), cfg["n_h2"] - nrev, replace=False)]
    macro = d2[int(rs.integers(len(d2)))]
    triples = [t for t in itertools.product(base, repeat=3) if T2._no_adjacent_repeat(t)]
    with_m = [t for t in triples if T2._contains(t, macro)]
    without_m = [t for t in triples if not T2._contains(t, macro)]
    wm_tr, wo_tr = [t for t in with_m if ok_pos(t)], [t for t in without_m if ok_pos(t)]
    d3 = [wm_tr[i] for i in rs.choice(len(wm_tr), min(cfg["macro_uses"], len(wm_tr)), replace=False)]
    d3 += [wo_tr[i] for i in rs.choice(len(wo_tr), cfg["n_d3"] - len(d3), replace=False)]
    hm_pool = [t for t in with_m if t not in d3]
    hmacro = [hm_pool[i] for i in rs.choice(len(hm_pool), cfg["n_hmacro"], replace=False)]
    h3_pool = [t for t in without_m if t not in d3]
    h3 = [h3_pool[i] for i in rs.choice(len(h3_pool), cfg["n_h3"], replace=False)]
    late_tr, hlate = [], []
    for q in late:
        for j in range(cfg["n_late_tasks"]):
            a, b = (int(v) for v in rs.choice(shown + latent, 2, replace=False))
            if a in latent:
                a = int(rs.choice(shown))
            if b in latent:
                b = int(rs.choice([s for s in shown if s != a]))
            late_tr.append([(q, a), (q, b), (q, a, b)][j % 3])
    for j in range(cfg["n_hlate"]):
        while True:
            q = late[j % len(late)]
            a, b = (int(v) for v in rs.choice(base, 2, replace=False))
            cand = [(b, q), (q, a), (q, a, b), (a, b, q)][int(rs.integers(4))]
            if cand not in late_tr and cand not in hlate:
                hlate.append(cand)
                break
    hprim = [(p,) for p in latent + late]
    h4m = []
    while len(h4m) < cfg["n_h4macro"]:
        a, b = (int(v) for v in rs.choice(base, 2))
        pos = int(rs.integers(3))
        cand = tuple([(macro + (a, b)), ((a,) + macro + (b,)), ((a, b) + macro)][pos])
        if T2._no_adjacent_repeat(cand) and cand not in h4m:
            h4m.append(cand)
    return dict(base=base, shown=shown, latent=latent, late=late, d1=d1, d2=d2, d3=d3, macro=macro,
                late_tr=late_tr, h2=h2, h3=h3, hmacro=hmacro, hlate=hlate, hprim=hprim, h4macro=h4m)


def make(cfg=None, seed=0):
    orig = T2._structure
    T2._structure = _structure_newfirst
    try:
        ep = T2.make(cfg or {}, seed)
    finally:
        T2._structure = orig
    ep.family = "T2-TAPE-newfirst(K-D)"
    return ep


if __name__ == "__main__":
    import sys
    e = make({}, int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print(T2.describe(e))
