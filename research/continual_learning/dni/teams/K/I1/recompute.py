"""Team K critic: recompute I1's load-bearing numbers from I1's raw result JSONs (read-only).

Run: taskset -c 103 /workspace/venvs/clr/bin/python recompute.py
Prints every number with its source directory. Writes nothing.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

I1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'I1', 'results')


def load(sub, pat):
    out = []
    for f in sorted(glob.glob(os.path.join(I1, sub, pat))):
        out.append((os.path.relpath(f, os.path.join(I1, '..')), json.load(open(f))))
    return out


def rate(recs, m, tag, lvl):
    x = [r['solved'] for r in recs if r['method'] == m and r['tag'] == tag and r['level'] == lvl]
    return (float(np.mean(x)) if x else float('nan')), len(x)


main = load('main', 'curriculum_p0.5_s*_B50000.json')
raws = load('rawsim', 'curriculum_p0.5_s*_B50000_rawsim.json')
print('== 1. L3 stream solve rate per seed, p_noise=0.5 (source: results/main, results/rawsim)')
M = ['frozen', 'macro', 'libra', 'libra_c', 'rawmem_eq', 'rawmem_inf']
per = defaultdict(list)
for f, r in main:
    row = []
    for m in M:
        v, n = rate(r['recs'], m, 'stream', 3)
        per[m].append(v)
        row.append(f'{m}={v:.3f}(n={n})')
    print(' ', f, ' '.join(row))
for f, r in raws:
    v, n = rate(r['recs'], 'rawsim_inf', 'stream', 3)
    per['rawsim_inf'].append(v)
for m, v in per.items():
    print(f'  mean over seeds {m:11s} L3 = {np.mean(v):.3f}  sd = {np.std(v):.3f}  per-seed {np.round(v, 3).tolist()}')

print('\n== 2. L3 solve by occurrence of the concept in the stream (1st..4th time the concept is shown)')
occ = defaultdict(lambda: defaultdict(list))
for f, r in main:
    seen = defaultdict(int)
    order = {}
    for rec in r['recs']:
        if rec['tag'] == 'stream' and rec['method'] == 'frozen':
            seen[rec['cid']] += 1
            order[rec['i']] = seen[rec['cid']]
    for rec in r['recs']:
        if rec['tag'] == 'stream' and rec['level'] == 3:
            occ[rec['method']][order[rec['i']]].append(rec['solved'])
for m in M:
    print(f'  {m:11s}', ' '.join(f'occ{k}: {np.mean(v):.2f} (n={len(v)})' for k, v in sorted(occ[m].items())))

print('\n== 3. L3 decision compute (primitive applications): medians, means, solved-only (source: results/main)')
for m in ['libra_c', 'rawmem_eq', 'rawmem_inf', 'macro']:
    dc = [x['decision_compute'] for _, r in main for x in r['recs']
          if x['method'] == m and x['tag'] == 'stream' and x['level'] == 3]
    dcs = [x['decision_compute'] for _, r in main for x in r['recs']
           if x['method'] == m and x['tag'] == 'stream' and x['level'] == 3 and x['solved']]
    print(f'  {m:11s} median {np.median(dc):>9,.0f}  mean {np.mean(dc):>9,.0f}  | solved-only median '
          f'{(np.median(dcs) if dcs else float("nan")):>9,.0f}  (n={len(dc)}, solved={len(dcs)})')

print('\n== 4. Lifetime compute = stream decisions + offline retries, and wall-clock seconds per method')
life = defaultdict(list)
wall = defaultdict(list)
for f, r in main:
    for m in r['timing']:
        dc = sum(x['decision_compute'] for x in r['recs'] if x['method'] == m and x['tag'] == 'stream')
        off = r['lib'].get(m, {}).get('offline_compute', 0)
        life[m].append((dc, off))
        wall[m].append(r['timing'][m])
for m in M:
    dcs = [a for a, _ in life[m]]
    offs = [b for _, b in life[m]]
    print(f'  {m:11s} online {np.mean(dcs):>11,.0f}  offline {np.mean(offs):>11,.0f}  total {np.mean(dcs) + np.mean(offs):>11,.0f}'
          f'  | wall s (stream only; learners incl. sleep+retries) mean {np.mean(wall[m]):5.1f} per-seed {np.round(wall[m], 1).tolist()}')

print('\n== 5. Bits of solved L3 stream programs under own prior vs uniform code; tokens (source: results/main)')
for m in ['libra', 'libra_c', 'macro']:
    b = [(x['map_bits'], 4.0 * x['map_inl'], x['map_tokens']) for _, r in main for x in r['recs']
         if x['method'] == m and x['tag'] == 'stream' and x['level'] == 3 and x['solved'] and 'map_bits' in x]
    if b:
        a = np.array(b)
        print(f'  {m:8s} n={len(b)}  bits {a[:, 0].mean():.1f} vs uniform {a[:, 1].mean():.1f}  '
              f'tokens mean {a[:, 2].mean():.2f}  token-count histogram {dict(zip(*np.unique(a[:, 2], return_counts=True)))}')

print('\n== 6. Retention / novel L3 (source: results/main)')
for tag in ('retention', 'novel'):
    for m in ['libra_c', 'rawmem_inf', 'macro']:
        v = [rate(r['recs'], m, tag, 3)[0] for _, r in main]
        dc = [x['decision_compute'] for _, r in main for x in r['recs'] if x['method'] == m and x['tag'] == tag and x['level'] == 3]
        print(f'  {tag:9s} {m:11s} L3 {np.mean(v):.3f} per-seed {np.round(v, 2).tolist()}  median compute {np.median(dc):,.0f}')

print('\n== 7. Library composition at end of stream (source: results/main lib entries)')
for f, r in main:
    li = r['lib']['libra_c']
    lens = [len(e['inl']) for e in li['entries']]
    print(f'  {f}: libra_c abstractions={li["size"] - 16} (inlined lengths {sorted(lens)}), cache={li["cache"]}, '
          f'offline={li["offline_compute"]:,}, retro_solved={li["retro_solved"]}')
