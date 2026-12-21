"""Diagnostic E: would a structured (parent-child) program prior beat the unigram-per-type prior the enumerator uses?

Train on verified programs at positions <= Q0; score later verified programs (bits):
  unigram     per-type distribution, Dirichlet around the innate prior (the learner's prior family)
  bigram      P(child | parent, argument slot) with Dirichlet back-off to the unigram (strength b)
  + retrieval the unigram/bigram combined with kernel retrieval over memory before each query (as ng/fast.py)
CPU only, seconds. Verified programs are the learner's own; generator metadata is not used.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from swm2.ng import prior as PR  # noqa: E402
from swm2.ws import dsl  # noqa: E402
from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.features import task_features  # noqa: E402
from swm2.ws.program import parse  # noqa: E402

WS = Path("/home/user/carc/ws")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"


def lit(n):
    return "LIT" if dsl.is_color_lit(n) else n


def edges(e, parent=("ROOT", 0), acc=None):
    """(parent name, slot, child name) for every node; the root's parent is ROOT."""
    acc = [] if acc is None else acc
    acc.append((parent[0], parent[1], lit(e[0])))
    for i, c in enumerate(e[1:]):
        edges(c, (lit(e[0]), i), acc)
    return acc


def uni_bits(e, P):
    return -sum(math.log2(P[c]) for _, _, c in edges(e))


def bi_bits(e, P, BG, b):
    s = 0.0
    for p, i, c in edges(e):
        ctx = BG.get((p, i))
        tot = sum(ctx.values()) if ctx else 0.0
        t = PR.TYP[c]
        # back off within the child's return type
        num = (ctx.get(c, 0.0) if ctx else 0.0) + b * P[c]
        den = (sum(v for k, v in ctx.items() if PR.TYP[k] == t) if ctx else 0.0) + b
        s -= math.log2(num / den)
    return s


def main(run="L1_main", q0=512):
    S = TaskStore(alt=False)
    rows = [json.loads(l) for l in (WS / run / "stream.jsonl").open()]
    items = []
    for r in rows:
        if r.get("corpus"):
            t = S.task(r["tid"])
            items.append({"pos": r["pos"], "e": parse(r["corpus"]), "f": task_features(t.demo_in, t.demo_out)})
    train = [it for it in items if it["pos"] <= q0]
    test = [it for it in items if it["pos"] > q0]
    cnt = Counter()
    BG = defaultdict(Counter)
    for it in train:
        cnt.update(PR.counts(it["e"]))
        for p, i, c in edges(it["e"]):
            BG[(p, i)][c] += 1
    out = {"n_train": len(train), "n_test": len(test)}
    for a in (0.5, 2.0):
        P = PR.posterior(cnt, PR.innate(), a * 100)   # broad prior: unigram fitted to training programs
        Pu = PR.posterior(cnt, PR.innate(), 1.0)
        out[f"unigram_a{a}"] = float(np.mean([uni_bits(it["e"], Pu) for it in test]))
        for b in (0.5, 1.0, 2.0, 4.0):
            out[f"bigram_b{b}"] = float(np.mean([bi_bits(it["e"], Pu, BG, b) for it in test]))
    out["innate"] = float(np.mean([uni_bits(it["e"], PR.innate()) for it in test]))
    # retrieval: Dirichlet around the unigram with kernel-weighted memory counts (fast path), and a per-query bigram
    F = np.array([it["f"] for it in items])
    sd = F.std(0) + 1e-6
    rb, rbb = [], []
    for it in test:
        mem = [m for m in items if m["pos"] < it["pos"]]
        Fm = np.array([m["f"] for m in mem])
        d = (Fm - it["f"]) / sd
        w = np.exp(-(d * d).sum(1) / (0.25 * len(sd)))
        ev = Counter()
        bg = defaultdict(Counter)
        for m, wi in zip(mem, w):
            for n, k in PR.counts(m["e"]).items():
                ev[n] += wi * k
            for p, i, c in edges(m["e"]):
                bg[(p, i)][c] += wi
        Pq = PR.posterior(ev, Pu, 2.0)
        rb.append(uni_bits(it["e"], Pq))
        merged = defaultdict(Counter)
        for k, v in BG.items():
            merged[k].update(v)
        for k, v in bg.items():
            for c, x in v.items():
                merged[k][c] += 4 * x                      # retrieved structure counts more than global structure
        rbb.append(bi_bits(it["e"], Pq, merged, 1.0))
    out["retrieval_unigram"] = float(np.mean(rb))
    out["retrieval_bigram"] = float(np.mean(rbb))
    print(json.dumps(out, indent=1))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"ng_structure_{run}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
