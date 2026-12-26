"""A1: per arm -- solved, any-correct, any-right-output (ignoring consistency), right-but-inconsistent, near misses,
truncation, reply length. Family-clustered intervals."""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict, Counter
R = rows()
inst = defaultdict(list)
for r in R:
    inst[(r['arm'], r['rep'], r['fam'])].append(r)
res = {}
for arm in HAIKU_ARMS + ["A_esc", "B_esc"]:
    keys = [k for k in inst if k[0] == arm]
    fam = defaultdict(lambda: defaultdict(float))
    for k in keys:
        rr = inst[k]; f = k[2]; d = fam[f]
        d['n_inst'] += 1
        d['solved'] += rr[0]['solved']
        d['any_correct'] += any(r['correct'] for r in rr)
        d['any_correct_avail'] += any(r['correct_avail'] for r in rr)
        d['any_right'] += any(r['right_output'] for r in rr)
        d['any_right_incons'] += any(r['right_output'] and not r['consistent'] for r in rr)
        d['any_right_only_incons'] += any(r['right_output'] for r in rr) and not any(r['correct'] for r in rr)
        d['calls'] += len(rr)
        d['correct'] += sum(r['correct'] for r in rr)
        d['right'] += sum(r['right_output'] for r in rr)
        d['consistent'] += sum(r['consistent'] for r in rr)
        d['maxtok'] += sum(r['finish'] == 'max_tokens' for r in rr)
        d['ctok'] += sum((r['completion_tokens'] or 0) for r in rr)
        d['noprog'] += sum(not r['has_prog'] for r in rr)
        d['near'] += sum((not r['consistent']) and r['mean_score'] >= 0.9 for r in rr)
        d['shape_ok'] += sum(r['test_shape_ok'] for r in rr)
    out = {}
    for m in ['solved', 'any_correct', 'any_correct_avail', 'any_right', 'any_right_incons', 'any_right_only_incons']:
        out[m] = boot({f: fam[f][m] / fam[f]['n_inst'] for f in fam})
    for m in ['correct', 'right', 'consistent', 'maxtok', 'noprog', 'near', 'shape_ok']:
        out['p_' + m] = ratio_boot({f: fam[f][m] for f in fam}, {f: fam[f]['calls'] for f in fam})
    out['ctok_per_call'] = ratio_boot({f: fam[f]['ctok'] for f in fam}, {f: fam[f]['calls'] for f in fam})
    res[arm] = out
    print(arm, len(keys), 'instances')
    for m, v in out.items():
        print('   ', m.ljust(22), fmt(v) if m != 'ctok_per_call' else f"{v[0]:.0f} [{v[1]:.0f},{v[2]:.0f}]")
json.dump(res, open(OUT / 'a1_basic.json', 'w'), indent=1)
