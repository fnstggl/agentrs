"""ARCH-X3 decisive toy experiments E1 (retention / composition / growth) and E2 (planning for unseen objectives).

Usage: taskset -c 48-55,96-103 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
       /workspace/venvs/clr/bin/python run_main.py --seed 0 --out results/main_s0.json
Seeds 0,1,2 = evaluation seeds; seed 100 = development seed (all tuning was done on seed 100 only).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from baselines import FQIPerTask, MLPReplay, cem_mpc_episode, random_episode
from fml import MechLibrary
from mechworld import MechWorld, OUExplorer, ctx_seed, make_stream, rollout


def make_methods(names, seed, rule='v2'):
    m = {}
    cp = (rule == 'v2')
    for n in names:
        if n == 'FML':
            m[n] = MechLibrary(cp_decide=cp, name=n)
        elif n == 'FML-dense':
            m[n] = MechLibrary(parent_mode='full', n_rff=64, cp_decide=cp, name=n)
        elif n == 'TML':
            m[n] = MechLibrary(groups=[list(range(6))], new_kappa=0.05, tau_merge=np.inf, cp_decide=cp, name=n)
        elif n == 'JointRidge':
            m[n] = MechLibrary(spawn=False, name=n)
        elif n == 'ForgetRidge':
            m[n] = MechLibrary(spawn=False, forget=0.98, name=n)
        elif n == 'MLP+replay':
            m[n] = MLPReplay(seed=seed, name=n)
        else:
            raise ValueError(n)
    return m


class CtxData:
    """Deterministic identification window + probe set per (seed, context) shared by all methods."""

    def __init__(self, world, seed, n_id=30, n_probe=150):
        self.world, self.seed, self.n_id, self.n_probe, self.cache = world, seed, n_id, n_probe, {}

    def __call__(self, ctx):
        if ctx not in self.cache:
            rng = np.random.default_rng(ctx_seed(self.seed, ctx, 1))
            idd = rollout(self.world, ctx, rng, self.n_id, reset_every=self.n_id)
            S, A, _ = rollout(self.world, ctx, rng, self.n_probe, reset_every=30)
            mu = self.world.mean_next(S, A, ctx)
            self.cache[ctx] = (idd, (S, A, mu))
        return self.cache[ctx]


def nmse(pred, mu):
    return float(((pred - mu) ** 2).sum() / ((mu - mu.mean(0)) ** 2).sum())


def id_accuracy(lib, assign, ctx):
    """For library learners: does the identified version's majority TRUE mechanism equal the true one?"""
    ok = tot = 0
    for gi, grp in enumerate(lib.groups):
        k = assign[gi]
        for jl, j in enumerate(grp):
            tot += 1
            if k is None or k not in lib.versions[gi]:
                continue
            cnt = {}
            for key, c in lib.versions[gi][k]['counts'].items():
                cnt[key[jl]] = cnt.get(key[jl], 0) + c
            if cnt and max(cnt, key=cnt.get) == ctx[j]:
                ok += 1
    return ok / tot


def unseen_combos(rng, visited, seen_versions, n, J=6):
    out, tries = [], 0
    while len(out) < n and tries < 10000:
        tries += 1
        c = tuple(int(rng.choice(sorted(seen_versions[j]))) for j in range(J))
        if c not in visited and c not in out:
            out.append(c)
    return out


def make_task(rng):
    k = 1 if rng.random() < 0.5 else 2
    G = sorted(rng.choice([2, 3, 4, 5], size=k, replace=False).tolist())
    g = rng.uniform(-0.7, 0.7, k)
    return G, g


def reward_fn(G, g):
    G = np.array(G)
    return lambda S: -((np.atleast_2d(S)[:, G] - g) ** 2).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=100)
    ap.add_argument('--nseg', type=int, default=120)
    ap.add_argument('--seglen', type=int, default=150)
    ap.add_argument('--methods', default='FML,TML,FML-dense,JointRidge,ForgetRidge,MLP+replay')
    ap.add_argument('--ckpts', default='10,30,60,90,120')
    ap.add_argument('--plan_ckpts', default='30,120')
    ap.add_argument('--n_plan', type=int, default=6)
    ap.add_argument('--n_unseen', type=int, default=20)
    ap.add_argument('--out', default='results/dev.json')
    ap.add_argument('--save_fml', default='')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--rule', default='v2', help='v1 = whole-window decision rule (first runs), v2 = change-point-aware')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seed = args.seed
    world = MechWorld(seed)
    stream = make_stream(seed, args.nseg)
    names = args.methods.split(',')
    methods = make_methods(names, seed, args.rule)
    cdata = CtxData(world, seed)
    ckpts = [int(x) for x in args.ckpts.split(',')]
    plan_ckpts = [int(x) for x in args.plan_ckpts.split(',') if x]
    rng = np.random.default_rng(30_000 + seed)
    pol = OUExplorer(np.random.default_rng(40_000 + seed))
    s = rng.uniform(-1, 1, world.J)
    res = dict(seed=seed, args=vars(args), stream=stream, n_true_mechanisms=world.J * world.M,
               per_seg={n: dict(modules=[], cur_nmse=[], storage=[]) for n in names},
               ckpt={}, plan={}, time={n: 0.0 for n in names},
               true_parents={f'{j},{v}': list(world.true_parents(j, v)) for j in range(6) for v in range(3)})
    visited, first_seen = [], {}
    seen_versions = [set() for _ in range(world.J)]
    tid = 0
    log_raw = [] if args.save_fml else None
    t0 = time.time()
    for seg, ctx in enumerate(stream):
        if ctx not in first_seen:
            first_seen[ctx] = seg; visited.append(ctx)
        for j in range(world.J):
            seen_versions[j].add(ctx[j])
        truth = np.array(ctx)
        for t in range(args.seglen):
            if tid % 40 == 0:
                s = rng.uniform(-1, 1, world.J)
            a = pol()
            s2 = world.step(s[None], a[None], ctx, rng)[0]
            if log_raw is not None:
                log_raw.append(np.concatenate([s, a, s2]))
            for n, m in methods.items():
                tt = time.time(); m.observe(s, a, s2, truth=truth, tid=tid); res['time'][n] += time.time() - tt
            s = s2; tid += 1
        (_, (PS, PA, PMU)) = cdata(ctx)
        for n, m in methods.items():
            res['per_seg'][n]['modules'].append(m.n_modules())
            res['per_seg'][n]['storage'].append(m.storage_floats())
            res['per_seg'][n]['cur_nmse'].append(nmse(m.predict(PS, PA), PMU))
        if (seg + 1) in ckpts:
            crng = np.random.default_rng(50_000 + seed * 1000 + seg)
            unseen = unseen_combos(crng, set(visited), seen_versions, args.n_unseen)
            ck = dict(past=[first_seen[c] for c in visited], unseen=[list(c) for c in unseen], m={})
            for n, m in methods.items():
                r = dict(past=[], unseen=[], past_idacc=[], unseen_idacc=[])
                for key, ctxs in (('past', visited), ('unseen', unseen)):
                    for c in ctxs:
                        (IS, IA, IS2), (PS, PA, PMU) = cdata(c)
                        f = m.adapted_predictor(IS, IA, IS2)
                        r[key].append(nmse(f(PS, PA), PMU))
                        if isinstance(m, MechLibrary) and m.spawn:
                            r[key + '_idacc'].append(id_accuracy(m, m.identify(IS, IA, IS2), c))
                if isinstance(m, MechLibrary):
                    r['purity'] = m.purity(); r['modules_per_group'] = m.modules_per_group()
                    r['n_events'] = {k: sum(1 for e in m.events if e[2] == k) for k in ('spawn', 'switch', 'merge')}
                ck['m'][n] = r
            res['ckpt'][seg + 1] = ck
            print(f'[seed {seed}] seg {seg+1} t={time.time()-t0:.0f}s ' + ' | '.join(
                f"{n}: mod={m.n_modules()} past={np.median(ck['m'][n]['past']):.3f} "
                f"unseen={np.median(ck['m'][n]['unseen']) if ck['m'][n]['unseen'] else float('nan'):.3f}"
                for n, m in methods.items()), flush=True)
        if (seg + 1) in plan_ckpts:
            prng = np.random.default_rng(60_000 + seed * 1000 + seg)
            unseen = unseen_combos(prng, set(visited), seen_versions, args.n_plan)
            pres = []
            for i, c in enumerate(unseen):
                G, g = make_task(prng)
                rew = reward_fn(G, g)
                s0 = prng.uniform(-1, 1, world.J)
                (IS, IA, IS2), _ = cdata(c)
                es = 70_000 + seed * 10_000 + seg * 10 + i
                row = dict(ctx=list(c), goal_vars=G, goal=g.tolist())
                row['oracle'] = cem_mpc_episode(lambda X, U: world.mean_next(X, U, c), rew, s0, world, c,
                                                np.random.default_rng(es), np.random.default_rng(es + 1))
                row['random'] = random_episode(rew, s0, world, c, np.random.default_rng(es),
                                               np.random.default_rng(es + 2))
                for n, m in methods.items():
                    f = m.adapted_predictor(IS, IA, IS2)
                    row[n] = cem_mpc_episode(f, rew, s0, world, c, np.random.default_rng(es),
                                             np.random.default_rng(es + 1))
                fq = FQIPerTask(seed=es).fit(world, c, rew, np.random.default_rng(es + 3), n=3000)
                row['FQI-per-task(3000 labelled)'] = fq.episode(rew, s0, world, c, np.random.default_rng(es))
                pres.append(row)
            res['plan'][seg + 1] = pres
            def ns(k):
                return np.mean([(r[k] - r['random']) / (r['oracle'] - r['random']) for r in pres])
            print(f'[seed {seed}] PLAN seg {seg+1}: ' + ' '.join(
                f'{k}={ns(k):.2f}' for k in list(methods) + ['FQI-per-task(3000 labelled)']), flush=True)
    res['wall'] = time.time() - t0
    for n, m in methods.items():
        if isinstance(m, MechLibrary):
            res.setdefault('final', {})[n] = dict(events=m.events[-400:], archive=len(m.archive),
                                                  purity=m.purity(), modules_per_group=m.modules_per_group())
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(res, fh, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    if args.save_fml and 'FML' in methods:
        m = methods['FML']
        m.save(args.save_fml + '.npz')
        np.save(args.save_fml + '_raw.npy', np.array(log_raw))
        prov = {f'{gi}:{k}': v['prov'] for gi in range(len(m.groups)) for k, v in m.versions[gi].items()}
        with open(args.save_fml + '_prov.json', 'w') as fh:
            json.dump(prov, fh)
        # reference predictions for the fresh-process persistence test
        ref = {}
        for c in visited[:20]:
            (IS, IA, IS2), (PS, PA, PMU) = cdata(c)
            ref[str(list(c))] = m.predict(PS, PA, m.identify(IS, IA, IS2)).tolist()
        with open(args.save_fml + '_refpred.json', 'w') as fh:
            json.dump(ref, fh)
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
