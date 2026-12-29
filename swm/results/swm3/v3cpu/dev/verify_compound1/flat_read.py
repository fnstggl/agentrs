import json,numpy as np
from scipy import stats
D='/tmp/claude-0/s/586355047453/scratchpad/verify_compound1/'; B='/home/user/agentrs/swm/results/swm3/v3cpu/runs/compound1/'
F={(r['h'],r['c']):r['flat'] for r in map(json.loads,open(D+'flat.jsonl'))}; S={q:json.load(open(f'{B}c.{q[0]}.{q[1]}.json')) for q in F}
H=sorted({h for h,_ in F}); print(len(F),'comps')
def iv(f):
    d=np.array([np.mean([f(h,c) for c in (0,1) if (h,c) in F]) for h in H]); n=len(d); q=stats.t.ppf(.975,n-1)*d.std(ddof=1)/n**.5
    return f'{d.mean():+.4f} [{d.mean()-q:+.4f},{d.mean()+q:+.4f}] {int((d>0).sum())}/{n}'
for m in ('128','1024'):
    L=lambda a:(lambda h,c:S[h,c]['loss'][a][m]); fl=lambda h,c:F[h,c][m]
    print(m,'flat loss',np.mean([fl(*q) for q in F]).round(4),'places',np.mean([F[q]['right'+m] for q in F]).round(2),'after16',np.mean([L('after 16')(*q) for q in F]).round(4))
    print('  after16 over flat own',iv(lambda h,c:fl(h,c)-L('after 16')(h,c)))
    print('  flat own over triples',iv(lambda h,c:L('scratch, triples')(h,c)-fl(h,c)))
    print('  flat own over pairs',iv(lambda h,c:L('scratch, pairs')(h,c)-fl(h,c)))
    print('  flat own over raw strong',iv(lambda h,c:L('raw, strong')(h,c)-fl(h,c)))
    print('  after4 over flat16',iv(lambda h,c:fl(h,c)-L('after 4')(h,c)))
