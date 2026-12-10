"""Aggregate run JSONs: mean accuracy by (block, level) for 'learn' and 'final', + CRL diagnostics.

usage: python summarize.py results/*.json  [--detail]
"""
import json
import sys
from collections import defaultdict

import numpy as np


def groups(r):
    g = defaultdict(list)
    for t in r['tasks']:
        inf = r['task_info'][str(t)]
        key = f"L{inf['level']}" if inf['block'] == 'main' else inf['block']
        g[key].append(t)
    return g


def main(paths, detail=False):
    runs = [json.load(open(p)) for p in paths]
    keys = ['L1', 'L2', 'L3', 'L4', 'L5', 'novel', 'dense']
    learners = []
    for r in runs:
        for k in r['learners']:
            if k not in learners:
                learners.append(k)
    for phase in ('learn', 'final'):
        print(f'\n=== {phase} accuracy (mean over tasks, then mean+-sd over runs; n={len(runs)} files) ===')
        print('learner'.ljust(20) + ''.join(k.rjust(13) for k in keys) + 'main-all'.rjust(13))
        for ln in learners:
            row = defaultdict(list)
            for r in runs:
                if ln not in r['learners']:
                    continue
                g = groups(r)
                d = r['learners'][ln][phase]
                for k in keys:
                    if g.get(k):
                        row[k].append(np.mean([d[str(t)] for t in g[k]]))
                mains = [t for t in r['tasks'] if r['task_info'][str(t)]['block'] == 'main']
                row['main'].append(np.mean([d[str(t)] for t in mains]))
            s = ln.ljust(20)
            for k in keys + ['main']:
                v = row[k]
                s += (f'{np.mean(v):.3f}+-{np.std(v):.2f}' if v else '-').rjust(13)
            print(s)
    print('\n=== CRL diagnostics (mean over runs) ===')
    for ln in learners:
        if not ln.startswith('crl'):
            continue
        L = [r['learners'][ln] for r in runs if ln in r['learners']]
        clos = [np.mean(list(x['closure'].values())) for x in L]
        closmax = [max(x['closure'].values()) for x in L]
        print(f"{ln}: lib={np.mean([x['lib_size'] for x in L]):.1f} helpers={np.mean([x['n_helpers'] for x in L]):.1f} "
              f"open_tasks={np.mean([x['open_tasks'] for x in L]):.1f} open_examples={np.mean([x['open_examples'] for x in L]):.0f} "
              f"false_commits={np.mean([len(x['false_commits']) for x in L]):.2f} "
              f"retro={np.mean([len(x['retro_solved']) for x in L]):.1f} upgrades={np.mean([len(x.get('upgrades', [])) for x in L]):.1f} "
              f"closure_mean={np.mean(clos):.1f} closure_max={np.mean(closmax):.1f} "
              f"time={np.mean([x['time'] for x in L]):.1f}s")
        hm = [h for x in L for h in x['helper_match']]
        if hm:
            print(f"    helpers: n={len(hm)} frac matching some generator concept>=0.97: "
                  f"{np.mean([h['best_any'] >= 0.97 for h in hm]):.2f}; matching a HIDDEN concept>=0.97: "
                  f"{np.mean([h['best_hidden'] >= 0.97 for h in hm]):.2f}")
        hr = [v for x in L for v in x['hidden_recovered']]
        if hr:
            print(f"    hidden concepts recovered by some unit (>=0.97 agreement): {np.mean([v >= 0.97 for v in hr]):.2f} of {len(hr)}")
        # retention: learn vs final on committed tasks
        drops = []
        for x in L:
            for t, c in x['committed'].items():
                if c:
                    drops.append(x['final'][t] - x['learn'][t])
        if drops:
            print(f"    committed-task final-learn acc change: min={min(drops):+.4f} mean={np.mean(drops):+.4f}")
    # compounding diagnostics for crl_full
    for ln in [l for l in learners if l == 'crl_full']:
        print(f'\n=== {ln}: library-relative vs raw size by level (committed heads) ===')
        rows = defaultdict(lambda: defaultdict(list))
        for r in runs:
            if ln not in r['learners']:
                continue
            x = r['learners'][ln]
            cls_by_task = {}
            for rec in x['log']:
                if 'cls' in rec and rec.get('accepted'):
                    cls_by_task[rec['task']] = rec['cls']
            for t in r['tasks']:
                inf = r['task_info'][str(t)]
                key = f"L{inf['level']}" if inf['block'] == 'main' else inf['block']
                if not x['committed'][str(t)]:
                    rows[key]['uncommitted'].append(1)
                    continue
                rows[key]['uncommitted'].append(0)
                rows[key]['closure'].append(x['closure'][str(t)])
                ru = x.get('reuse', {}).get(str(t))
                if ru:
                    rows[key]['old10'].append(int(ru['n_old10'] > 0))
                    rows[key]['span'].append(ru['span'])
        print('level   frac_uncommitted  closure(raw-circuit units)  head-fanin<=3  frac_heads_using_units>=10_tasks_old  mean_span')
        for key in ['L1', 'L2', 'L3', 'L4', 'L5', 'novel', 'dense']:
            d = rows.get(key)
            if not d:
                continue
            f = lambda v: f'{np.mean(v):.2f}' if v else '-'
            print(f"{key:6s}  {f(d['uncommitted']):>16s}  {f(d['closure']):>26s}  {'yes':>12s}  {f(d['old10']):>36s}  {f(d['span']):>9s}")
    if detail:
        r = runs[0]
        for ln in learners:
            if not ln.startswith('crl'):
                continue
            print(f'\n--- {ln} per-task log (run 0) ---')
            for rec in r['learners'][ln]['log']:
                t = rec['task']
                inf = r['task_info'][str(t)]
                print(f"t={t:3d} L{inf['level']} {inf['block']:6s} fan{inf['fan_in']} cls={rec['cls']:4s} "
                      f"L={rec['L']:6.1f} Lnull={rec['L_null']:6.1f} acc={rec['accepted']!s:5s} P={rec['P']} "
                      f"learn={r['learners'][ln]['learn'][str(t)]:.3f} final={r['learners'][ln]['final'][str(t)]:.3f}")


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    main(args, detail='--detail' in sys.argv)
