import sys, json, random
sys.path.insert(0, '.')
from common_adv import *
D = json.load(open('/tmp/claude-0/s/454347990715/scratchpad/a6_raw.json'))
prior = D['prior']; GN = list(prior)
fams = {int(k): v for k, v in D['fams'].items()}
out = {'stream_prior': prior}
# (1) D24 equivariance per g (families with a correct program; majority of correct programs pass)
eq = {g: [] for g in GN}
for f, recs in fams.items():
    corr = [r for r in recs if r['correct']]
    if not corr: continue
    for g in GN:
        eq[g].append(sum(r['pass_final'][g] for r in corr) / len(corr) >= 0.5)
out['d24_equivariance'] = {g: (sum(v) / len(v), len(v)) for g, v in eq.items()}
print('D24 families with a correct program:', len(eq['rot90']))
print('equivariance rate  g: stream | D24')
for g in GN: print(f'   {g:9s} {prior[g]:.2f} | {sum(eq[g])/len(eq[g]):.2f}')
# (2) per g pass rates, correct vs consistent-wrong, family-averaged over families with both
both = {f: recs for f, recs in fams.items() if any(r['correct'] for r in recs) and any(r['consistent'] and not r['correct'] for r in recs)}
print('families with both correct and consistent-wrong programs:', len(both), sorted(both))
per_g = {}
for g in GN:
    pc = [sum(r['pass_final'][g] for r in recs if r['correct']) / sum(r['correct'] for r in recs) for recs in both.values()]
    pw = [sum(r['pass_final'][g] for r in recs if r['consistent'] and not r['correct']) / sum(r['consistent'] and not r['correct'] for r in recs) for recs in both.values()]
    per_g[g] = (sum(pc) / len(pc), sum(pw) / len(pw))
    print(f'   {g:9s} P(pass|correct) {per_g[g][0]:.2f}  P(pass|consistent-wrong) {per_g[g][1]:.2f}')
out['per_g_pass_correct_vs_wrong'] = per_g
# (3) within-family AUC of the stream-weighted score
def score(r, w): return sum(w[g] * r['pass_final'][g] for g in GN)
def auc_fam(recs, w):
    c = [score(r, w) for r in recs if r['correct']]; x = [score(r, w) for r in recs if r['consistent'] and not r['correct']]
    s = sum((a > b) + 0.5 * (a == b) for a in c for b in x)
    return s / (len(c) * len(x))
for name, w in [('stream-weighted', prior), ('uniform', {g: 1.0 for g in GN}), ('geometric-only', {g: (1.0 if g in ('rot90','rot180','rot270','flipLR','flipUD','transpose','antitr') else 0.0) for g in GN})]:
    a = {f: auc_fam(recs, w) for f, recs in both.items()}
    b = boot(a)
    out[f'auc_{name}'] = b
    print(f'within-family AUC ({name}): {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]  per family:', {f: round(v, 2) for f, v in a.items()})
# (4) evidence value with 2 examples: wrong-but-consistent-on-2 programs rejected by the real 3rd example vs by augmentation
rej = {'third_wrong': [], 'third_right': [], 'aug_wrong': [], 'aug_right': [], 'augS_wrong': [], 'augS_right': []}
G_strong = [g for g in GN if prior[g] >= 0.5]
fam_ev = {}
for f, recs in fams.items():
    c2 = [r for r in recs if r['c2'] and r['third_ok'] is not None]
    if not c2: continue
    d = {}
    for lab, sel in [('wrong', [r for r in c2 if not r['c2_right']]), ('right', [r for r in c2 if r['c2_right']])]:
        if not sel: continue
        d['third_' + lab] = sum(not r['third_ok'] for r in sel) / len(sel)
        d['aug_' + lab] = sum(not all(r['pass_two'].values()) for r in sel) / len(sel)
        d['augS_' + lab] = sum(not all(r['pass_two'][g] for g in G_strong) for r in sel) / len(sel)
        d['n_' + lab] = len(sel)
    fam_ev[f] = d
print('G_strong (stream rate >= .5):', G_strong)
for k in ['third', 'aug', 'augS']:
    for lab in ['wrong', 'right']:
        v = {f: d[k + '_' + lab] for f, d in fam_ev.items() if k + '_' + lab in d}
        if v:
            b = boot(v); out[f'reject_{k}_{lab}'] = (b, len(v))
            print(f'P(rejected by {k:5s} | consistent-on-2, {lab:5s} on test) = {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}] over {len(v)} families')
json.dump(out, open(OUT / 'a6_augment.json', 'w'), indent=1)
