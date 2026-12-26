"""Diagnostic A: how much do earlier tasks tell the learner about later ones, at the level of its own programs?

For every verified experience program (the L1 corpus, base form), compare its description length (bits) under
  global      the unigram-per-type prior fitted to all OTHER verified programs (leave-one-out) + innate pseudo-counts
  family      a local prior from k other verified programs of the same generator family (concept/layout/selector/action)
  concept     ... from k programs of the same concept but a different family
  other       ... from k programs of other concepts (matched k)
Local priors are Dirichlet mixtures: P = (n_o + a*P_global) / (N_t + a), per return type. Also structural overlap:
shared parent-child pairs and shared subtrees (size >= 2) with the support programs.

Generator metadata is used ONLY to form these analysis groups; it is never a learner input. CPU only, seconds.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from swm2.ws import dsl  # noqa: E402
from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.program import Registry, names, parse, subtrees, size  # noqa: E402
from swm2.ws.recognition import counts_of, vocab_of  # noqa: E402

WS = Path("/home/user/carc/ws")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
VOC, TYP = vocab_of(Registry())
BYT = defaultdict(list)
for n in VOC:
    BYT[TYP[n]].append(n)


def dist(counter: Counter, base: dict | None, a: float) -> dict:
    """Per-type probabilities: (count + a * base) / (N_t + a); base None -> innate-weighted pseudo-counts."""
    out = {}
    for t, ns in BYT.items():
        if base is None:
            w = {n: a * math.exp(dsl.INNATE_LOGW.get(n, 0.0)) + counter.get(n, 0) for n in ns}
        else:
            w = {n: a * base[n] + counter.get(n, 0) for n in ns}
        z = sum(w.values())
        for n in ns:
            out[n] = w[n] / z
    return out


def bits(e, P) -> float:
    return -sum(math.log2(P[n]) for n in counts_elems(e))


def counts_elems(e):
    return [n for n, k in counts_of(names(e)).items() for _ in range(k)]


def pairs(e, acc=None):
    acc = set() if acc is None else acc
    p = "LIT" if dsl.is_color_lit(e[0]) else e[0]
    for i, c in enumerate(e[1:]):
        acc.add((p, i, "LIT" if dsl.is_color_lit(c[0]) else c[0]))
        pairs(c, acc)
    return acc


def subs(e):
    return {s for s in (str(x) for x in subtrees(e) if size(x) >= 2)}


def main(run="L1_main", k=3, a=4.0, seed=0):
    S = TaskStore(alt=False)
    rows = [json.loads(l) for l in (WS / run / "stream.jsonl").open()]
    corp = [(r["tid"], parse(r["corpus"])) for r in rows if r.get("corpus")]
    meta = {t: S.meta(t) for t, _ in corp}
    fam = {t: "/".join(str(meta[t].get(x)) for x in ("concept", "layout", "selector", "action")) for t, _ in corp}
    con = {t: meta[t]["concept"] for t, _ in corp}
    total = Counter()
    for _, e in corp:
        total.update(counts_of(names(e)))
    rng = random.Random(seed)
    by_fam, by_con = defaultdict(list), defaultdict(list)
    for t, e in corp:
        by_fam[fam[t]].append((t, e))
        by_con[con[t]].append((t, e))
    res = defaultdict(list)
    for t, e in corp:
        loo = total.copy()
        loo.subtract(counts_of(names(e)))
        Pg = dist(+loo, None, 0.5)                      # same pseudo-count scale as the learner (alpha = 0.5)
        groups = {
            "family": [x for x in by_fam[fam[t]] if x[0] != t],
            "concept": [x for x in by_con[con[t]] if fam[x[0]] != fam[t]],
            "other": [x for x in corp if con[x[0]] != con[t]],
        }
        if len(groups["family"]) < 1:
            continue
        kk = min(k, len(groups["family"]))
        rec = {"tid": t, "global": bits(e, Pg), "k": kk}
        for g, pool in groups.items():
            if len(pool) < kk:
                rec[g] = None
                continue
            sup = rng.sample(pool, kk)
            c = Counter()
            for _, se in sup:
                c.update(counts_of(names(se)))
            rec[g] = bits(e, dist(c, Pg, a))
            sp = set().union(*(pairs(se) for _, se in sup))
            ss = set().union(*(subs(se) for _, se in sup))
            pe, se_ = pairs(e), subs(e)
            rec[g + "_pairs"] = len(pe & sp) / max(1, len(pe))
            rec[g + "_subtrees"] = len(se_ & ss) / max(1, len(se_))
        for g in ("family", "concept", "other"):
            if rec.get(g) is not None:
                res[g].append(rec)
    out = {"run": run, "k": k, "a": a, "n_programs": len(corp),
           "n_families": len(by_fam), "families_with_2plus": sum(1 for v in by_fam.values() if len(v) >= 2)}
    for g, rs in res.items():
        d = [r["global"] - r[g] for r in rs]
        out[g] = {"n": len(rs), "mean_global_bits": sum(r["global"] for r in rs) / len(rs),
                  "mean_local_bits": sum(r[g] for r in rs) / len(rs), "mean_saving_bits": sum(d) / len(d),
                  "frac_saving_gt_2bits": sum(x > 2 for x in d) / len(d),
                  "frac_worse": sum(x < 0 for x in d) / len(d),
                  "pairs_shared": sum(r[g + "_pairs"] for r in rs) / len(rs),
                  "subtrees_shared": sum(r[g + "_subtrees"] for r in rs) / len(rs)}
    return out


if __name__ == "__main__":
    allr = {}
    for run in ("L1_main", "L1_shuf"):
        for k in (1, 3):
            r = main(run, k=k)
            allr[f"{run}|k{k}"] = r
            print(run, "k", k, json.dumps({g: {x: round(v, 3) if isinstance(v, float) else v for x, v in r[g].items()}
                                           for g in ("family", "concept", "other")}), r["n_programs"],
                  r["n_families"], r["families_with_2plus"])
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "ng_learnability_experience.json").write_text(json.dumps(allr, indent=1))
