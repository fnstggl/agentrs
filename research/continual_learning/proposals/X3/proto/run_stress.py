"""ARCH-X3 stress tests (predicted failure modes of the Factored Mechanism Library).

  --mode base    : the standard MechWorld stream (reference)
  --mode drift   : variable 2's mechanism drifts CONTINUOUSLY (pre-activation interpolates v0->v1->v0 over the
                   stream) -- violates the 'finite set of recurring versions' assumption.
  --mode coarse  : the agent observes only every 2nd step (action held) -- the 2-step map has in-degree > 2 and a
                   change in one mechanism changes the 2-step maps of its descendants (dense shift).
  --mode hidden  : variable 4 is unobserved -- variable 5 depends on it, so var-5 'versions' become
                   (v4, v5) combinations (partial observability).
Learners: FML and JointRidge (+TML).  Metrics: modules per variable vs true count, purity, current-context NMSE,
retention / unseen-combination NMSE with identification.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from fml import MechLibrary
from mechworld import MechWorld, OUExplorer, ctx_seed, make_stream


def view_fns(mode):
    if mode == 'hidden':
        keep = [0, 1, 2, 3, 5]
        return keep
    return list(range(6))


def collect(world, ctx, rng, n, mode, drift=None, reset_every=25):
    """Transitions in the agent's VIEW. coarse: (s_t, a_t, s_{t+2}) with a held for 2 steps."""
    keep = view_fns(mode)
    S, A, S2, MU = [], [], [], []
    pol = OUExplorer(rng)
    s = rng.uniform(-1, 1, 6)
    for t in range(n):
        if t % reset_every == 0:
            s = rng.uniform(-1, 1, 6)
        a = pol()
        if mode == 'coarse':
            mid = world.step(s[None], a[None], ctx, rng, drift)[0]
            mu = None
            s2 = world.step(mid[None], a[None], ctx, rng, drift)[0]
        else:
            mu = world.mean_next(s[None], a[None], ctx, drift)[0]
            s2 = mu + world.noise * rng.standard_normal(6)
        S.append(s[keep]); A.append(a); S2.append(s2[keep]); MU.append(mu[keep] if mu is not None else s2[keep])
        s = s2
    return np.array(S), np.array(A), np.array(S2), np.array(MU)


def nmse(pred, mu):
    return float(((pred - mu) ** 2).sum() / ((mu - mu.mean(0)) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mode', default='base')
    ap.add_argument('--nseg', type=int, default=60)
    ap.add_argument('--seglen', type=int, default=150)
    ap.add_argument('--out', default='')
    ap.add_argument('--rule', default='v2')
    args = ap.parse_args()
    torch.set_num_threads(1)
    seed, mode = args.seed, args.mode
    world = MechWorld(seed)
    stream = make_stream(seed, args.nseg)
    keep = view_fns(mode)
    Jv = len(keep)
    cp = args.rule == 'v2'
    learners = dict(FML=MechLibrary(J=Jv, cp_decide=cp, name='FML'),
                    TML=MechLibrary(J=Jv, groups=[list(range(Jv))], new_kappa=0.05, tau_merge=np.inf, cp_decide=cp,
                                    name='TML'),
                    JointRidge=MechLibrary(J=Jv, spawn=False, name='JointRidge'))
    rng = np.random.default_rng(30_000 + seed)
    pol = OUExplorer(np.random.default_rng(40_000 + seed))
    s = rng.uniform(-1, 1, 6)
    res = dict(seed=seed, mode=mode, stream=stream, per_seg={n: dict(modules=[], cur=[]) for n in learners},
               drift_alpha=[])
    t0 = time.time(); tid = 0
    total = args.nseg * args.seglen
    for seg, ctx in enumerate(stream):
        truth = np.array(ctx)[keep]
        if mode == 'hidden':
            truth = truth.copy(); truth[-1] = ctx[5] * 3 + ctx[4]  # label = (v4, v5) combination for var 5
        for t in range(args.seglen):
            drift = None
            if mode == 'drift':
                ph = tid / total
                al = float(1 - abs(1 - 2 * ph))  # 0 -> 1 -> 0
                drift = {2: (al, 1 if ctx[2] != 1 else 2)}
            if tid % 40 == 0:
                s = rng.uniform(-1, 1, 6)
            a = pol()
            if mode == 'coarse':
                mid = world.step(s[None], a[None], ctx, rng, drift)[0]
                s2 = world.step(mid[None], a[None], ctx, rng, drift)[0]
            else:
                s2 = world.step(s[None], a[None], ctx, rng, drift)[0]
            for m in learners.values():
                m.observe(s[keep], a, s2[keep], truth=truth, tid=tid)
            s = s2; tid += 1
        prng = np.random.default_rng(ctx_seed(seed, ctx, 7) + seg)
        if mode == 'drift':
            res['drift_alpha'].append(al)
        PS, PA, PS2, PMU = collect(world, ctx, prng, 150, mode, drift)
        for n, m in learners.items():
            res['per_seg'][n]['modules'].append(m.modules_per_group())
            res['per_seg'][n]['cur'].append(nmse(m.predict(PS, PA), PMU))
        if (seg + 1) % 10 == 0:
            print(f'[{mode} s{seed}] seg {seg+1} t={time.time()-t0:.0f}s ' + ' | '.join(
                f"{n}: mods={m.modules_per_group()} cur={np.mean(res['per_seg'][n]['cur'][-10:]):.3f}"
                for n, m in learners.items()), flush=True)
    # final retention / composition with identification (not meaningful for drift -> skipped)
    if mode != 'drift':
        visited = list(dict.fromkeys(stream))
        seen = [set(c[j] for c in stream) for j in range(6)]
        crng = np.random.default_rng(90_000 + seed)
        unseen = []
        while len(unseen) < 20:
            c = tuple(int(crng.choice(sorted(seen[j]))) for j in range(6))
            if c not in visited and c not in unseen:
                unseen.append(c)
        res['final'] = {}
        for n, m in learners.items():
            out = {}
            for key, ctxs in (('past', visited), ('unseen', unseen)):
                vals = []
                for c in ctxs:
                    r = np.random.default_rng(ctx_seed(seed, c, 11))
                    IS, IA, IS2, _ = collect(world, c, r, 30, mode, reset_every=30)
                    PS, PA, PS2, PMU = collect(world, c, r, 150, mode)
                    f = m.adapted_predictor(IS, IA, IS2)
                    vals.append(nmse(f(PS, PA), PMU))
                out[key] = vals
            out['purity'] = m.purity(); out['modules'] = m.modules_per_group()
            res['final'][n] = out
            print(f'[{mode} s{seed}] FINAL {n}: modules={out["modules"]} purity={out["purity"]:.3f} '
                  f'past med={np.median(out["past"]):.3f} unseen med={np.median(out["unseen"]):.3f}', flush=True)
    res['true_versions_seen'] = [len(set(c[j] for c in stream)) for j in range(6)]
    res['true_v4v5_combos_seen'] = len(set((c[4], c[5]) for c in stream))
    res['wall'] = time.time() - t0
    out = args.out or f'results/stress_{mode}_s{seed}_{args.rule}.json'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as fh:
        json.dump(res, fh, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('done', res['wall'])


if __name__ == '__main__':
    main()
