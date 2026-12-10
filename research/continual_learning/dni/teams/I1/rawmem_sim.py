"""Non-oracle "frozen model + perfect raw memory" baseline for the LIBRA toy.

The frozen searcher keeps every past task's raw examples. At decision time it retrieves the k past tasks most similar
to the current one under a FIXED embedding of the example pairs (mean output image, mean output-minus-input image,
and global statistics; cosine similarity), re-solves them from raw data (recursively, each retrieved task retrieving
among tasks older than itself, up to `depth` levels), and searches the current task with their solutions and all
sub-fragments as macros (same generous prior as the oracle variant). Compute = all primitive applications.

  The top-level decision first tries plain frozen search with half the cap (so it is never worse than frozen on
  base-reachable tasks); retrieved tasks are re-solved with retrieval directly.
  rawsim_eq : the whole decision is capped at the learner's budget B
  rawsim_inf: every sub-search gets B (total compute is logged)
"""
import argparse
import json
import math
import os
import time

import numpy as np

import grids as g
from toy_libra import C3, NTR, NTE, World, make_stream, score, search


def embed(task):
    xs = g.decode(task.xtr, NTR).astype(float)
    ys = g.decode(task.ytr, NTR).astype(float)
    sym = lambda a, f: float(np.mean([np.mean(z == f(z)) for z in a]))
    stats = [xs.mean(), ys.mean(), np.mean(xs != ys), sym(ys, np.fliplr), sym(ys, np.flipud), sym(ys, np.transpose),
             np.mean(np.diff(ys, axis=1) != 0), np.mean(np.diff(ys, axis=2) != 0)]
    v = np.concatenate([ys.mean(0).ravel(), (ys - xs).mean(0).ravel(), 8.0 * np.array(stats)])
    return v / (np.linalg.norm(v) + 1e-9)


def rawsim_solve(idx, mem, embs, per_search, cap, k=4, depth=2, direct_first=True):
    """Solve memory item / current task `idx` (index into mem; mem[:idx] is its past).

    The top-level decision first tries a plain frozen search (budget min(per_search, cap/2)) so that retrieval can
    never make it worse than the frozen model on easy tasks; only if that fails does it retrieve and re-solve."""
    task = mem[idx]
    used, full, frags = 0, set(), set()
    if direct_first:
        base = [(o,) for o in range(g.NOPS)]
        sols, u, first = search(task.xtr, task.ytr, base, [4.0] * g.NOPS, min(per_search, cap // 2), C3, max_sols=1)
        if sols:
            return tuple(o for t in sols[0][1] for o in base[t]), first
        used += u
    if depth > 0 and idx > 0:
        sims = embs[:idx] @ embs[idx]
        for j in np.argsort(-sims)[:k]:
            if used >= cap:
                return None, used
            p, u = rawsim_solve(int(j), mem, embs, per_search, cap - used, k, depth - 1, direct_first=False)
            used += u
            if p is not None:
                full.add(p)
                for l in range(2, len(p)):
                    for i in range(len(p) - l + 1):
                        frags.add(p[i:i + l])
    frags -= full
    rest = [(o,) for o in range(g.NOPS)] + sorted(frags)
    toks = sorted(full) + rest
    costs = ([1 + math.log2(len(full))] * len(full) if full else []) + \
            [(1 if full else 0) + math.log2(len(rest))] * len(rest)
    b = min(per_search, cap - used)
    if b <= 0:
        return None, used
    sols, u, first = search(task.xtr, task.ytr, toks, costs, b, C3, max_sols=1)
    used += first if sols else u
    if not sols:
        return None, used
    return tuple(o for t in sols[0][1] for o in toks[t]), used


def run(seed, kind, budget, p_noise, out_dir, k=4, depth=2):
    t0 = time.time()
    world = World(seed)
    stream, probes, novel = make_stream(world, kind, seed, p_noise=p_noise)
    recs = []
    mem = list(stream)
    embs = np.stack([embed(t) for t in mem + probes + novel])
    for i, task in enumerate(stream):
        for m, cap in (('rawsim_eq', budget), ('rawsim_inf', 10 ** 12)):
            p, used = rawsim_solve(i, mem, embs, budget, cap, k, depth)
            ok, pix = score(task, p) if p is not None else (False, 0.0)
            recs.append(dict(i=i, method=m, level=task.level, cid=task.cid, tag='stream', solved=bool(ok), pix=pix,
                             decision_compute=used, found=p is not None, lib=g.NOPS))
    allmem = mem + probes + novel
    for qi, task in enumerate(probes + novel):
        idx = len(mem) + qi
        # probes may retrieve from the whole stream only: put the probe right after the stream in a private view
        view = mem + [task]
        vembs = np.vstack([embs[:len(mem)], embs[idx][None]])
        for m, cap in (('rawsim_eq', budget), ('rawsim_inf', 10 ** 12)):
            p, used = rawsim_solve(len(mem), view, vembs, budget, cap, k, depth)
            ok, pix = score(task, p) if p is not None else (False, 0.0)
            recs.append(dict(i=-1, method=m, level=task.level, cid=task.cid, tag=task.tag, solved=bool(ok), pix=pix,
                             decision_compute=used, found=p is not None, lib=g.NOPS))
    res = dict(seed=seed, kind=kind, p_noise=p_noise, budget=budget, recs=recs, lib={}, timing={},
               wall=time.time() - t0, k=k, depth=depth)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'{kind}_p{p_noise}_s{seed}_B{budget}_rawsim.json'), 'w') as f:
        json.dump(res, f)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--kind', default='curriculum')
    ap.add_argument('--budget', type=int, default=50000)
    ap.add_argument('--p_noise', type=float, default=0.5)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--out', default='results/rawsim')
    a = ap.parse_args()
    from toy_libra import summarize
    for s in a.seeds:
        print(summarize(run(s, a.kind, a.budget, a.p_noise, a.out, a.k, a.depth)), flush=True)
