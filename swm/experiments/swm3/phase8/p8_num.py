"""Cycle 12: a benchmark nobody built for this learner. "Numbers n such that ..." sequences of the OEIS (https://oeis.org, CC BY-SA 4.0).

    python p8_num.py data                # needs stripped.gz and names.gz from oeis.org in /home/user/carc/cand/oeis
    python p8_num.py screen              # design split only: what untrained search solves, and whether hard tasks share parts

A task is one strictly increasing sequence whose members up to 512 are all listed. The learner sees which of 1..256 belong; 257..384 is practice
feedback (never shown before an answer); 385..512 is hidden and only scored. Sequence names are used for analysis and for choosing
related tasks, never shown to the learner. Raw data and rules stay outside the repository. The RESERVE split is never loaded.
"""
import argparse
import gzip
import json
import multiprocessing as mp
import pickle
import time
from collections import Counter, defaultdict

import numpy as np

import p8common as C                                                           # noqa: F401  (puts swm/src on the path)
from p8common import P8, RES
from swm2.sl import nums as N

SRC, OUT = P8.parent / "cand" / "oeis", P8 / "num"
L1, L2, L3 = 256, 384, 512
rng_ = lambda a, b: ((1 << (b + 1)) - 1) ^ ((1 << a) - 1)                        # bits a..b
FIT, FB, HID, ALL = rng_(1, L1), rng_(L1 + 1, L2), rng_(L2 + 1, L3), rng_(1, L3)
SPLIT = (("design", 1500), ("experience", 3000), ("related", 3000), ("query", 1000))   # the rest is RESERVE
pc = lambda s: bin(s).count("1")


def make_data():
    sets, first = {}, {}
    for line in gzip.open(SRC / "stripped.gz", "rt"):
        if line[0] == "#":
            continue
        a, s = line.split(" ", 1)
        v = [int(x) for x in s.strip().strip(",").split(",") if x]
        if len(v) < 20 or v[0] < 0 or v[-1] < L3 or any(y <= x for x, y in zip(v, v[1:])):
            continue
        k = sum(1 << x for x in v if 1 <= x <= L3)
        if min(pc(k & FIT), L1 - pc(k & FIT)) < 8 or min(pc(k), L3 - pc(k)) < 16 or k in first:
            continue
        first[k] = a
        sets[a] = k
    ids = sorted(sets)
    ids = [ids[i] for i in np.random.default_rng(20261223).permutation(len(ids))]
    out, p = {}, 0
    for name, n in SPLIT:
        out[name] = {a: sets[a] for a in ids[p:p + n]}
        p += n
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "splits.pkl").open("wb") as h:
        pickle.dump(out, h)
    keep = {a for d in out.values() for a in d}
    nm = {}
    for line in gzip.open(SRC / "names.gz", "rt"):
        a = line[:7]
        if a in keep:
            nm[a] = line[8:].strip()
    with (OUT / "names.pkl").open("wb") as h:
        pickle.dump(nm, h)
    json.dump(ids[p:], (OUT / "reserve_ids.json").open("w"))
    print("tasks", len(ids), {k: len(v) for k, v in out.items()}, "reserve (not stored)", len(ids) - p)


def split(name) -> dict:
    with (OUT / "splits.pkl").open("rb") as h:
        return pickle.load(h)[name]


def untrained(tasks: dict, budget: int) -> dict:
    """One enumeration without memory serves all tasks. A task counts as solved by the first rule that fits 1..256 AND the feedback range; every
    rule costs one evaluation. Returns id -> (evaluations, expression, right on the hidden range)."""
    want, got = defaultdict(list), {}
    for a, s in tasks.items():
        want[s & (FIT | FB)].append(a)

    def hit(e, v, ev):
        for a in want.pop(v[0] & (FIT | FB), ()):
            got[a] = (ev, e, (v[0] ^ tasks[a]) & HID == 0)
        return False
    N.search([N.View()], N.costs(N.INNATE, {}), {}, budget, hit)
    return got


def _reach(j):
    """All sets one or two cheap steps away from a given set, looked up among the hard tasks. Oracle: the part is the TRUE set of another hard task,
    completed beyond 512 by nothing, so only operations that need no larger numbers can be right."""
    a, s = j
    H, pool, hits = _G["hard"], _G["pool"], {}
    un = [(n, f(s)) for n, f in N.UN.items()]
    for step, base in enumerate([[("S", s)] + un]):
        for n, x in base:
            if n != "S" and (x & ALL) in H:
                hits.setdefault(H[x & ALL], (n,))
            for m, y in pool:
                for b, f in N.BI.items():
                    for z in ((f(x, y),) if b in N.SYM else (f(x, y), f(y, x))):
                        t = H.get(z & ALL)
                        if t is not None and t != a:
                            hits.setdefault(t, (n, b, m))
    hits.pop(a, None)
    return a, hits


_G: dict = {}


def screen(a):
    D, nm = split("design"), pickle.load((OUT / "names.pkl").open("rb"))
    t0 = time.time()
    U = untrained(D, a.B)
    ev = sorted(v[0] for v in U.values())
    print("design tasks", len(D), "| solved without memory at", {b: sum(e <= b for e in ev) for b in (1000, 5000, 20000, 100000, 1000000) if b <= a.B},
          "| right on the hidden range", sum(v[2] for v in U.values()), "| s", round(time.time() - t0))
    hard = {s: k for k, s in D.items() if k not in U or U[k][0] > 100000}
    pool = []
    N.search([N.View()], N.costs(N.INNATE, {}), {}, a.pool, lambda e, v, n: pool.append((repr(e), v[0])) and False)
    _G.update(hard=hard, pool=pool)
    with mp.get_context("fork").Pool(a.workers) as p:
        R = dict(p.imap_unordered(_reach, [(k, s) for s, k in hard.items()], chunksize=4))
    got = defaultdict(list)
    for src, h in R.items():
        for t, how in h.items():
            got[t].append((src, how))
    print("hard at 100k:", len(hard), "| one or two steps from ANOTHER hard task (true set as part):", len(got), "| pool", len(pool), "| s", round(time.time() - t0))
    for t, q in sorted(got.items())[:a.show]:
        print("  ", t, nm[t][:90], " <- ", q[0][1], q[0][0], nm[q[0][0]][:70])
    with (OUT / "screen.pkl").open("wb") as h:
        pickle.dump({"untrained": U, "hard": list(hard.values()), "reach": dict(got)}, h)
    w = Counter(" ".join(nm[k].split()[:3]) for k in hard.values())
    print("most common openings among hard tasks", w.most_common(14))
    print("examples solved", [(U[k][0], nm[k][:60]) for k in list(U)[:400:40]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("data", "screen"))
    ap.add_argument("--B", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pool", type=int, default=60)
    ap.add_argument("--show", type=int, default=25)
    a = ap.parse_args()
    {"data": lambda a: make_data(), "screen": screen}[a.cmd](a)
