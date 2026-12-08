"""Aggregate ARCH-X3 stress tests (results/stress_<mode>_s<seed>.json) and the T4 check into markdown."""
import glob
import json
import sys

import numpy as np

TAG = sys.argv[1] if len(sys.argv) > 1 else 'v1'


def ms(x, f='{:.3f}'):
    x = np.asarray(x, float)
    return (f + ' ± ' + f).format(np.mean(x), np.std(x)) if len(x) else 'n/a'


out = []
out.append('| mode | learner | seeds | final modules (total) | modules per variable (mean over seeds) | purity | '
           'current-ctx NMSE (last 10 seg) | past-ctx NMSE median | unseen-combo NMSE median |')
out.append('|' + '---|' * 9)
for mode in ['drift', 'coarse', 'hidden']:
    R = [json.load(open(p)) for p in sorted(glob.glob(f'results/stress_{mode}_s*_{TAG}.json'))]
    if not R:
        continue
    for n in ['FML', 'TML', 'JointRidge']:
        mods = [r['per_seg'][n]['modules'][-1] for r in R]
        tot = [sum(m) for m in mods]
        per = np.mean(np.array(mods), 0).round(1).tolist()
        cur = [np.mean(r['per_seg'][n]['cur'][-10:]) for r in R]
        if mode != 'drift':
            pur = [r['final'][n]['purity'] for r in R]
            pm = [np.median(r['final'][n]['past']) for r in R]
            um = [np.median(r['final'][n]['unseen']) for r in R]
        else:
            pur = pm = um = []
        out.append(f'| {mode} | {n} | {len(R)} | {ms(tot, "{:.1f}")} | {per} | {ms(pur)} | {ms(cur)} | {ms(pm)} | '
                   f'{ms(um)} |')
    extra = ''
    if mode == 'hidden':
        extra = f'true (v4,v5) combinations visited: {[r["true_v4v5_combos_seen"] for r in R]}; ' \
                f'true versions per visible var: {[r["true_versions_seen"] for r in R][0]}'
    if mode == 'drift':
        v2 = [[m[2] for m in r['per_seg']['FML']['modules']] for r in R]
        extra = 'FML var-2 (drifting) modules at segments 10/20/30/40/50: ' + \
                str([[x[i] for i in (9, 19, 29, 39, 49)] for x in v2])
    out.append(f'\n{mode}: {extra}\n')
for T4TAG in ['v2']:
  try:
    T = json.load(open(f'results/check_T4_{T4TAG}.json'))
    out.append(f'\nT4 check, rule {T4TAG} (well-specified world, 6 variables x 5000 steps, 3 seeds per tau):\n')
    out.append('| tau_new | spawns under T4 null (window entirely from active mechanism) | T4 bound N*e^-tau (sum over vars) | '
               'duplicate spawns after a genuine change | true spawns / true new versions | final modules (sum; true 18) | purity |')
    out.append('|---|---|---|---|---|---|---|')
    for tau in sorted({t['tau'] for t in T}):
        rows = [t for t in T if t['tau'] == tau]
        out.append(f"| {tau:g} | {ms([r['h0_spawns'] for r in rows], '{:.1f}')} | "
                   f"{rows[0]['T4_bound_total']:.2f} | {ms([r['change_dup_spawns'] for r in rows], '{:.1f}')} | "
                   f"{ms([r['true_spawns'] for r in rows], '{:.1f}')} / {rows[0]['true_new_versions']} | "
                   f"{ms([sum(r['modules']) for r in rows], '{:.1f}')} | {ms([r['purity'] for r in rows])} |")
  except FileNotFoundError:
    pass
txt = '\n'.join(out)
print(txt)
open(f'results/stress_tables_{TAG}.md', 'w').write(txt + '\n')
