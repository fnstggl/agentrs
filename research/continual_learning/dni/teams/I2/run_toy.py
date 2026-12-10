"""Run one (world seed, K) cell of the I2 toy and write a JSON record.

usage: taskset -c 103 python run_toy.py --seed 0 --K 64 --out results/s0_K64.json [--no-mlp]
"""
import argparse
import json
import os
import sys
import time

for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import ConceptWorld          # noqa: E402
from crl import CRL                     # noqa: E402
import baselines as B                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--K', type=int, default=64)
    ap.add_argument('--eps', type=float, default=0.05)
    ap.add_argument('--margin', type=float, default=8.0)
    ap.add_argument('--tau_close', type=float, default=0.12)
    ap.add_argument('--lik', default='det')
    ap.add_argument('--admit', default='all')
    ap.add_argument('--coop', type=int, default=0)
    ap.add_argument('--passes', type=int, default=1)
    ap.add_argument('--prior', default='uniform')
    ap.add_argument('--hidden', type=float, default=0.2)
    ap.add_argument('--p_fan3', type=float, default=0.3)
    ap.add_argument('--jitter', type=float, default=0.75)
    ap.add_argument('--n_test', type=int, default=4000)
    ap.add_argument('--no-mlp', action='store_true')
    ap.add_argument('--mlp_steps', type=int, default=300)
    ap.add_argument('--mlp_lr', type=float, default=1e-3)
    ap.add_argument('--mlp_wd', type=float, default=0.0)
    ap.add_argument('--mlp_width', type=int, default=256)
    ap.add_argument('--variants', default='full,raw,stopgrow')
    ap.add_argument('--mlp_only', default='')
    ap.add_argument('--no-retrieval', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    t0 = time.time()
    W = ConceptWorld(seed=a.seed, hidden_frac=a.hidden, p_fan3=a.p_fan3, jitter=a.jitter)
    rng = np.random.default_rng(1000 + a.seed * 7 + a.K)
    tasks = W.task_order
    data_pass = [{t: W.sample_task(t, a.K, a.eps, rng) for t in tasks} for _ in range(a.passes)]
    data = data_pass[0] if a.passes == 1 else {t: (np.concatenate([d[t][0] for d in data_pass]),
                                                  np.concatenate([d[t][1] for d in data_pass])) for t in tasks}
    # baselines (retrieval, MLPs) get ALL passes' data for a task at its first visit (favours them)
    Xte = rng.integers(0, 2, size=(a.n_test, W.n_in), dtype=np.uint8)
    Yte = W.eval_all(Xte)                     # noise-free truth for every concept
    n_main = sum(1 for t in tasks if W.concepts[t]['block'] == 'main')
    stageA = max(1, n_main // 4)
    info = {t: W.concepts[t] for t in tasks}

    def acc(pred, t):
        return float((pred == Yte[:, t]).mean())

    res = dict(args=vars(a), tasks=[int(t) for t in tasks], stageA=stageA,
               task_info={int(t): dict(level=int(info[t]['level']), block=info[t]['block'],
                                       fan_in=len(info[t]['parents'])) for t in tasks},
               n_concepts=len(W.concepts),
               n_hidden=int(sum(c['hidden'] for c in W.concepts)),
               learners={})

    # ------------------------------------------------ CRL variants
    for var in ([] if a.variants == 'none' else a.variants.split(',')):
        ts = time.time()
        g = CRL(W.n_in, margin=a.margin, use_library=(var != 'raw'), retry=(var == 'full'),
                tau_close=a.tau_close, lik=a.lik, admit=a.admit,
                coop=bool(a.coop) and var == 'full', prior=a.prior, seed=a.seed)
        learn, per_task_time = {}, {}
        for i, t in enumerate(tasks):
            if var == 'stopgrow' and i == stageA:
                g.grow = False
            tt = time.time()
            g.learn_task(t, *data_pass[0][t])
            per_task_time[t] = time.time() - tt
            F = g.features(Xte)
            learn[t] = acc(g.predict(t, Xte, F), t)
        for p in range(1, a.passes):
            for t in tasks:
                g.revisit(t, *data_pass[p][t])
        F = g.features(Xte)
        final = {t: acc(g.predict(t, Xte, F), t) for t in tasks}
        # diagnostics
        closure = {t: g.task_closure(t) for t in tasks}
        reuse = {}
        for t in tasks:
            if g.heads[t][0] != 'unit':
                continue
            h = g.heads[t][1]
            cu = g.closure_units(h)
            hs = g.unit_meta[h - W.n_in]['step']
            steps = [g.unit_meta[u - W.n_in]['step'] for u in cu]
            reuse[int(t)] = dict(span=int(hs - min(steps)), n_units=len(cu),
                                 n_old10=int(sum(hs - s_ >= 10 for s_ in steps)))
        committed = {t: g.heads[t][0] == 'unit' for t in tasks}
        false_commit = [int(t) for t in tasks if committed[t] and final[t] < 0.9]
        # helpers vs hidden generator concepts
        hidden_ids = [j for j, c in enumerate(W.concepts) if c['hidden']]
        helper_match = []
        for ui, meta in enumerate(g.unit_meta):
            if meta['origin'] not in ('helper', 'coop'):
                continue
            v = F[:, W.n_in + ui]
            best_any, best_hidden = 0.0, 0.0
            for j in range(len(W.concepts)):
                ag = float((v == Yte[:, j]).mean()); ag = max(ag, 1 - ag)
                best_any = max(best_any, ag)
                if j in hidden_ids:
                    best_hidden = max(best_hidden, ag)
            helper_match.append(dict(unit=ui, best_any=best_any, best_hidden=best_hidden))
        hidden_recovered = []
        for j in hidden_ids:
            vj = Yte[:, j]
            m = 0.0
            for ui in range(len(g.units)):
                ag = float((F[:, W.n_in + ui] == vj).mean()); m = max(m, ag, 1 - ag)
            hidden_recovered.append(m)
        res['learners'][f'crl_{var}'] = dict(
            learn={int(t): v for t, v in learn.items()}, final={int(t): v for t, v in final.items()},
            closure={int(t): int(v) for t, v in closure.items()}, reuse=reuse,
            committed={int(t): bool(v) for t, v in committed.items()},
            lib_size=len(g.units), n_helpers=sum(m['origin'] == 'helper' for m in g.unit_meta),
            open_tasks=len(g.open), open_examples=int(sum(len(v[1]) for v in g.open.values())),
            false_commits=false_commit, retro_solved=[dict(task=int(r['task']), at_lib=r['at_lib'], cls=r['cls'])
                                                      for r in g.retro_solved],
            helper_match=helper_match, hidden_recovered=hidden_recovered,
            upgrades=[dict(task=int(u['task']), cls=u['cls']) for u in g.upgrades],
            coop_log=g.coop_log, reopened=g.reopened,
            log=[{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}
                 for r in g.log],
            time=time.time() - ts, per_task_time={int(t): v for t, v in per_task_time.items()})
        print(f'[{var}] lib={len(g.units)} open={len(g.open)} mean_final='
              f'{np.mean(list(final.values())):.3f} time={time.time()-ts:.1f}s', flush=True)

    # ------------------------------------------------ retrieval / frozen-feature baselines
    ts = time.time()
    for k in ((1, 5) if not a.no_retrieval else ()):
        p = {int(t): acc(B.knn_predict(*data[t], Xte, k=k), t) for t in tasks}
        res['learners'][f'knn_raw_k{k}'] = dict(learn=p, final=p)
    if not a.no_retrieval:
        RF = B.RandomFeatures(W.n_in, seed=a.seed)
        Phite = RF(Xte)
        p = {int(t): acc(B.kernel_ridge_loo(RF(data[t][0]), data[t][1], Phite), t) for t in tasks}
        res['learners']['rf_ridge'] = dict(learn=p, final=p)
    print(f'[retrieval] {time.time()-ts:.1f}s', flush=True)

    # ------------------------------------------------ MLPs
    if not a.no_mlp:
        ts = time.time()
        cfg = dict(steps=a.mlp_steps, lr=a.mlp_lr, wd=a.mlp_wd, width=a.mlp_width, batch=256)
        out = B.run_mlps(tasks, data, Xte, W.n_in, len(tasks), cfg, a.seed, stageA,
                         only=(set(a.mlp_only.split(',')) if a.mlp_only else None))
        for name, d in out.items():
            res['learners'][name] = dict(learn={int(t): acc(d['learn'][t], t) for t in tasks},
                                         final={int(t): acc(d['final'][t], t) for t in tasks})
        print(f'[mlp] {time.time()-ts:.1f}s', flush=True)

    res['wall'] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(res, f)
    print(f'done {res["wall"]:.1f}s -> {a.out}')


if __name__ == '__main__':
    main()
