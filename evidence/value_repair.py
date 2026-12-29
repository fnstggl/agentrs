"""Posthoc graph comparisons after the purchase test. No new claims."""
from value_read import *
rows=load('vfix')
assert [r['id'] for r in rows]==list(range(10100,10196))
diag=[json.loads(s) for s in open('value_diagnosis.jsonl')]
assert [r['id'] for r in diag]==[r['id'] for r in rows]
out={'runtime_sum':sum(r['ms'] for r in rows)/1000}
for t,k in product(types,['live','impact']):
    d=[r[t][k] for r in rows]
    init=np.array([r['initial'] for r in d])
    z=out[t+' '+k]={'initial':init.mean(0).tolist(),'extra':np.mean([r['extra'] for r in d])}
    for mode in ['plain','robust']:
        score=np.array([r[mode]['loss'] for r in d])
        z[mode]=dict(mean=score.mean(0).tolist(),gain=[stats(v) for v in (init-score).T],
          changes=[rows[i]['id'] for i,r in enumerate(d) if r[mode]['accept']])
    if t=='related':
        z['diagnostic']=[{f:float(np.mean([r[k][i][f] for r in diag])) for f in diag[0][k][0]} for i in range(3)]
        z['missing']=[r['id'] for r in diag if not r['available']]
        z['fraction']=float(sum(r[k][2]['live'] for r in diag if not r['available'])/init[:,0].sum())
print(json.dumps(out,indent=1))
