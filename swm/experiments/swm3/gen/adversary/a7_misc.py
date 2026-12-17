"""A7: (i) power/identifiability of the 24-family test; (ii) version-space ambiguity at n=2 vs n=3; (iii) mode
collapse: do independent conversations converge on the same WRONG output?; (iv) where B lost vs won; (v) charge that
perfect selection could save (ceiling of 'wrong submissions as designed experiments')."""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict, Counter
import numpy as np
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS]
out = {}
inst = defaultdict(list)
for r in R: inst[(r['arm'], r['rep'], r['fam'])].append(r)
# (i) power: family-level paired SD of B-A on solve (mean of reps) and per-call P(correct)
def famvals(arm, m):
    d = defaultdict(list)
    for (a, rep, f), rr in inst.items():
        if a == arm:
            d[f].append(rr[0]['solved'] if m == 'solved' else sum(r[m] for r in rr) / len(rr))
    return {f: sum(v) / len(v) for f, v in d.items()}
pw = {}
for m in ['solved', 'correct', 'mean_score']:
    a, b = famvals('A', m), famvals('B', m)
    diff = np.array([b[f] - a[f] for f in a]); sd = diff.std(ddof=1)
    mde = 2.8 * sd / np.sqrt(len(diff))
    base = np.mean(list(a.values()))
    pw[m] = {'paired_sd': sd, 'mde80_24fam': mde, 'A_mean': base, 'fams_needed_for_+10pts_or_+1pt': (2.8 * sd / (0.10 if m == 'solved' else 0.01)) ** 2 if m != 'mean_score' else None}
    print(f'power {m}: paired SD {sd:.3f}, MDE(80%,24 fam) {mde:.3f}, A mean {base:.3f}', pw[m]['fams_needed_for_+10pts_or_+1pt'])
# replicate-only noise: A rep1 vs rep2
a1 = {f: v for (a, rep, f), rr in inst.items() if a == 'A' and rep == 1 for v in [rr[0]['solved']]}
a2 = {f: v for (a, rep, f), rr in inst.items() if a == 'A' and rep == 2 for v in [rr[0]['solved']]}
print('A rep1 vs rep2 solve: discordant families', sum(a1[f] != a2[f] for f in a1), 'of', len(a1))
out['power'] = pw
# (ii) ambiguity: per instance, distinct test outputs among programs consistent with the examples available at call time
amb = {2: [], 3: []}
for k, rr in inst.items():
    for n in (2, 3):
        outs = Counter(r['test_out_key'] for r in rr if r['consistent_avail'] and r['n_avail'] == n and r['test_out_key'])
        if outs:
            right = {r['test_out_key'] for r in rr if r['right_output']}
            amb[n].append((len(outs), any(o in right for o in outs), outs.most_common(1)[0][0] in right))
for n, v in amb.items():
    if v:
        print(f'n_avail={n}: instances with a consistent program {len(v)}, mean distinct outputs {np.mean([x[0] for x in v]):.2f}, '
              f'share with >1 output {np.mean([x[0] > 1 for x in v]):.2f}, right among them {np.mean([x[1] for x in v]):.2f}, modal is right {np.mean([x[2] for x in v]):.2f}')
out['ambiguity'] = {n: {'instances': len(v), 'mean_distinct': float(np.mean([x[0] for x in v])), 'right_present': float(np.mean([x[1] for x in v])), 'modal_right': float(np.mean([x[2] for x in v]))} for n, v in amb.items() if v}
# (iii) mode collapse among round-1 (independent) replies with a valid test output
coll = defaultdict(list); wrongshare = defaultdict(list)
for (a, rep, f), rr in inst.items():
    r1 = [r for r in rr if r['round'] == 1 and r['test_out_key']]
    if len(r1) < 3: continue
    c = Counter(r['test_out_key'] for r in r1)
    n = len(r1)
    p_coll = sum(v * (v - 1) for v in c.values()) / (n * (n - 1))
    coll[a].append(p_coll)
    allv = [r for r in rr if r['test_out_key']]
    cw = Counter(r['test_out_key'] for r in allv if not r['right_output'])
    if cw: wrongshare[a].append(cw.most_common(1)[0][1] / len(allv))
for a in HAIKU_ARMS:
    print(f'{a}: P(two independent round-1 replies give the same test output) {np.mean(coll[a]):.3f}; share of all proposals giving the modal WRONG output {np.mean(wrongshare[a]):.3f}')
out['mode_collapse'] = {a: {'round1_collision': float(np.mean(coll[a])), 'modal_wrong_share': float(np.mean(wrongshare[a]))} for a in HAIKU_ARMS}
# (iv) B vs A per family: solve diff vs mean_score diff vs reply length diff
sa, sb = famvals('A', 'solved'), famvals('B', 'solved')
ma, mb = famvals('A', 'mean_score'), famvals('B', 'mean_score')
la, lb_ = famvals('A', 'completion_tokens'), famvals('B', 'completion_tokens')
wins = [f for f in sa if sb[f] > sa[f]]; losses = [f for f in sa if sb[f] < sa[f]]
print('B wins', wins, 'losses', losses)
dm = np.array([mb[f] - ma[f] for f in sa]); dl = np.array([lb_[f] - la[f] for f in sa])
print('families where B mean pair score < A:', int((dm < 0).sum()), 'of 24; corr(B-A length, B-A score) =', round(float(np.corrcoef(dl, dm)[0, 1]), 3))
print('score diff in B-win families', [round(float(mb[f] - ma[f]), 3) for f in wins], ' in B-loss families', [round(float(mb[f] - ma[f]), 3) for f in losses])
out['B_vs_A'] = {'wins': len(wins), 'losses': len(losses), 'fams_score_lower': int((dm < 0).sum()), 'corr_len_score': float(np.corrcoef(dl, dm)[0, 1])}
# (v) charge ceiling: in solved instances, wrong submissions before the right one, by arm (traces)
for pre in ['tA', 'tB']:
    T = traces(pre)
    ws = [sum(1 for s in t['submits'] if s['correct'] is False) for _, _, t in T if t['solved']]
    print(pre, 'solved instances', len(ws), 'mean wrong submits before success', round(float(np.mean(ws)), 2), 'max', max(ws))
    out['wrong_before_success_' + pre] = float(np.mean(ws))
json.dump(out, open(OUT / 'a7_misc.json', 'w'), indent=1, default=float)
