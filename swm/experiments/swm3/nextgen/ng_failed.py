"""Diagnostic D (within task): does a FAILED search contain information about the right program?

Tasks: verified experience programs of an L1 run (truth = the learner's own verified corpus program, base form; no
hidden outputs). For each task, search with the innate (E0) grammar at a small budget b. Tasks solved at b are
skipped (not failures). From the failed search, take evidence of equal total mass (2 programs' worth) from:

  nearmiss   top candidates by the change-aware near-miss score (ng/nearmiss.py; identity/blank controls)
  pixel      top candidates by naive all-cell pixel agreement (the background-heavy metric we were warned about)
  random     uniformly sampled candidates the search generated (same count)

Measures: description length (bits) of the truth program under the innate prior vs the Dirichlet posterior with
each evidence source; then a re-search at budget b with each posterior grammar, against the innate grammar at 2b
(equal total compute). Test outputs are read only to score.

    python ng_failed.py --run L1_main --budget 2000 --workers 4
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from swm2.ng import prior as PR  # noqa: E402
from swm2.ng.nearmiss import NearMissCollector  # noqa: E402
from swm2.ws import dsl  # noqa: E402
from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.grid import clear_cache  # noqa: E402
from swm2.ws.program import Grammar, Registry, enumerate_programs, parse  # noqa: E402

WS = Path("/home/user/carc/ws")
NG = Path("/home/user/carc/ng")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
_S = None
_A = None


class Pixel:
    def __init__(self, ys, keep=64):
        self.ys, self.keep, self.items = ys, keep, []

    def __call__(self, expr, vals, lp, evals):
        s = [float((v == y).mean()) if isinstance(v, np.ndarray) and v.shape == y.shape else 0.0
             for v, y in zip(vals, self.ys)]
        self.items.append((float(np.mean(s)), lp, expr))
        if len(self.items) > 4 * self.keep:
            self.items.sort(key=lambda r: (-r[0], -r[1]))
            self.items = self.items[:self.keep]


class Reservoir:
    def __init__(self, k, seed):
        self.k, self.rng, self.items, self.n = k, random.Random(seed), [], 0

    def __call__(self, expr, vals, lp, evals):
        self.n += 1
        if len(self.items) < self.k:
            self.items.append(expr)
        else:
            j = self.rng.randrange(self.n)
            if j < self.k:
                self.items[j] = expr


def evidence(exprs, weights, mass=2.0) -> Counter:
    if not exprs:
        return Counter()
    z = sum(weights)
    ev = Counter()
    for e, w in zip(exprs, weights):
        for n, k in PR.counts(e).items():
            ev[n] += mass * w / z * k
    return ev


def correct(found, tid):
    outs = _S.test_outputs(tid)
    for f in found:
        if all(p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(f.preds, outs)):
            return True
    return False


def one(item):
    tid, prog = item
    a = _A
    t = _S.task(tid)
    truth = parse(prog)
    P0 = PR.innate()
    G0 = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    nm = NearMissCollector(t.demo_in, t.demo_out, keep=64)
    px = Pixel(t.demo_out)
    rv = Reservoir(a.n_ev, seed=hash(tid) % 10 ** 6)

    def obs(expr, vals, lp, evals):
        nm(expr, vals, lp, evals)
        px(expr, vals, lp, evals)
        rv(expr, vals, lp, evals)
    clear_cache()
    t0 = time.process_time()
    r = enumerate_programs(t.demo_in, t.demo_out, t.test_in, G0, a.budget, observe=obs)
    cpu0 = time.process_time() - t0
    out = {"tid": tid, "solved_at_b": bool(r.found), "n_candidates": nm.n_seen, "cpu_search": cpu0,
           "bits_innate": PR.bits(truth, P0)}
    if r.found:
        return out
    best = nm.best(a.n_ev)
    pxb = sorted(px.items, key=lambda q: (-q[0], -q[1]))[:a.n_ev]
    srcs = {"nearmiss": ([b[4] for b in best], [b[0] for b in best]),
            "pixel": ([b[2] for b in pxb], [max(b[0], 1e-6) for b in pxb]),
            "random": (list(rv.items), [1.0] * len(rv.items))}
    out["n_nearmiss"] = len(best)
    out["nearmiss_top"] = best[0][0] if best else None
    for k, (ex, w) in srcs.items():
        P = PR.posterior(evidence(ex, w), P0, a.a)
        out[f"bits_{k}"] = PR.bits(truth, P)
        if a.research and ex:
            clear_cache()
            rr = enumerate_programs(t.demo_in, t.demo_out, t.test_in, Grammar(Registry(), PR.logw(P)), a.budget)
            out[f"resolve_{k}"] = bool(rr.found)
            out[f"correct_{k}"] = correct(rr.found, tid)
    if a.research:
        clear_cache()
        rr = enumerate_programs(t.demo_in, t.demo_out, t.test_in, G0, 2 * a.budget)
        out["resolve_innate_2b"] = bool(rr.found)
        out["correct_innate_2b"] = correct(rr.found, tid)
    return out


def main():
    global _S, _A
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--n-ev", type=int, default=16)
    ap.add_argument("--a", type=float, default=4.0)
    ap.add_argument("--research", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    _A = a = ap.parse_args()
    _S = TaskStore(alt=False)
    rows = [json.loads(l) for l in (WS / a.run / "stream.jsonl").open()]
    items = [(r["tid"], r["corpus"]) for r in rows if r.get("corpus")]
    if a.limit:
        items = items[:a.limit]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        res = list(p.imap(one, items, chunksize=2))
    NG.mkdir(parents=True, exist_ok=True)
    (NG / f"failed_{a.run}_b{a.budget}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    fails = [r for r in res if not r["solved_at_b"]]
    summ = {"run": a.run, "budget": a.budget, "n_tasks": len(res), "n_failed_at_b": len(fails),
            "with_nearmiss": sum(1 for r in fails if r.get("n_nearmiss")), "wall": time.time() - t0}
    for k in ("nearmiss", "pixel", "random"):
        d = [r["bits_innate"] - r[f"bits_{k}"] for r in fails]
        summ[k] = {"mean_bits_saved": float(np.mean(d)), "median_bits_saved": float(np.median(d)),
                   "frac_saved_gt_1bit": float(np.mean([x > 1 for x in d])), "frac_worse": float(np.mean([x < 0 for x in d]))}
        if a.research:
            summ[k]["resolved"] = sum(r.get(f"resolve_{k}", False) for r in fails)
            summ[k]["correct"] = sum(r.get(f"correct_{k}", False) for r in fails)
    if a.research:
        summ["innate_2b"] = {"resolved": sum(r["resolve_innate_2b"] for r in fails),
                             "correct": sum(r["correct_innate_2b"] for r in fails)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"ng_failed_{a.run}_b{a.budget}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
