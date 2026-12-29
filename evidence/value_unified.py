"""Inspect the second repair intervention separately from the lock."""
from value_read import *
x=load('vbalanced')
assert [r['id'] for r in x]==list(range(10100,10196))
out={'runtime_sum':sum(r['ms'] for r in x)/1000}
for t,k in product(types,['live','impact']):
    d=[r[t][k] for r in x]
    init=np.array([r['initial'] for r in d])
    loss=np.array([r['loss'] for r in d])
    changed=[v['id'] for v,g in zip(x,d) if abs(g['loss'][0]-g['initial'][0])>1e-9]
    out[t+' '+k]={'before':init.mean(0).tolist(),'after':loss.mean(0).tolist(),
      'gains':[stats(v) for v in (init-loss).T],'changes':changed,
      'switches':sum((r['before']>0)!=(r['odds']>0) for r in d)}
print(json.dumps(out,indent=1))
