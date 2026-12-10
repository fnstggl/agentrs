"""Team K critic: how novel are I1's "novel" probes? Regenerates I1's World(seed) (read-only import of I1 code)
and joins with I1's result JSONs. Writes nothing.

Run: taskset -c 103 /workspace/venvs/clr/bin/python novelty.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
I1 = os.path.join(HERE, '..', '..', 'I1')
sys.path.insert(0, I1)
import toy_libra as T  # noqa: E402


def sub(a, b):
    """is tuple a a contiguous sub-sequence of tuple b"""
    return any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


tot = {}
for seed in range(5):
    w = T.World(seed)
    res = json.load(open(os.path.join(I1, 'results', 'main', f'curriculum_p0.5_s{seed}_B50000.json')))
    solved = {}
    for r in res['recs']:
        if r['tag'] == 'novel':
            solved[(r['method'], r['cid'])] = r['solved']
    seen2 = [tuple(c['comps']) for c in w.concepts if c['level'] == 2]
    seen3 = [tuple(c['comps']) for c in w.concepts if c['level'] == 3]
    print(f'seed {seed}: seen L2 comps {seen2}  seen L3 comps {seen3}')
    for c in w.novel:
        comps = tuple(c['comps'])
        if c['level'] == 3:
            flags = dict(reverse_of_seen=comps[::-1] in seen3,
                         shares_a_component_with_seen_L3=any(set(comps) & set(s) for s in seen3),
                         both_comps_streamed=all(x in [d['cid'] for d in w.concepts if d['level'] == 2] for x in comps))
        else:
            flags = dict(contains_seen_L2_as_subspan=any(sub(s, comps) for s in seen2),
                         contains_seen_pair=any(sub(s[i:i + 2], comps) for s in seen2 for i in range(len(s) - 1)),
                         inl_len=len(c['inl']))
        st = {m: solved.get((m, c['cid'])) for m in ('libra_c', 'libra', 'macro', 'rawmem_inf')}
        print(f'   novel L{c["level"]} cid={c["cid"]} comps={comps} {flags} solved={st}')
        for k, v in flags.items():
            if isinstance(v, bool):
                tot.setdefault((c['level'], k), []).append(v)
        for m, v in st.items():
            for k, f in flags.items():
                if isinstance(f, bool):
                    tot.setdefault((c['level'], k, f, m), []).append(v)
print('\nSUMMARY (5 seeds)')
for k, v in sorted(tot.items(), key=str):
    if len(k) == 2:
        print(f'  L{k[0]} {k[1]}: {sum(v)}/{len(v)}')
for k, v in sorted(tot.items(), key=str):
    if len(k) == 4:
        print(f'  L{k[0]} {k[1]}={k[2]} -> {k[3]} solve {np.mean(v):.2f} (n={len(v)})')
