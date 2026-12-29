"""Read the locked experiment. The unit is the whole source history."""
import json
from pathlib import Path
import numpy as np
from itertools import product

def load(stem,n=24):
    return [json.loads(s) for i in range(n) for s in Path(f'{stem}_{i}.jsonl').read_text().splitlines()]
rng=np.random.default_rng(81051)
samples=np.hstack([rng.choice(np.arange(i,96,4),(10000,24)) for i in range(4)])
types=['related','foreign']
ordinary=['variance','entropy','impact','reduction','fixed']
def stats(x):
    assert np.isfinite(x).all()
    return dict(mean=float(x.mean()),interval=np.percentile(x[samples].mean(1),[2.5,97.5]).tolist(),
        wins=int((x>1e-10).sum()),losses=int((x< -1e-10).sum()),
        by_type=x.reshape(-1,4).mean(0).tolist(),without_best=float((x.sum()-x.max())/95))
def report(rows):
    assert [r['id'] for r in rows]==list(range(10100,10196))
    out={}
    for t in types:
        for r in rows:
            for k,a in r[t]['out'].items():
                if k!='cross':
                    assert len(set(a['ids']))==len(a['ids']) and all(0<=i<24 for i in a['ids'])
                    assert len(a['ids']) in ([4,8] if k=='halt' else [8])
        def data(k):return np.array([r[t]['out'][k]['loss'] for r in rows])
        area=lambda k:(data(k)*np.array([.25,.5,.25])[None,:,None]).sum(axis=1)
        z={}
        for k in rows[0][t]['out']:
            if k=='halt':continue
            z[k]=dict(loss=data(k).mean(axis=0).tolist(),area=area(k).mean(axis=0).tolist(),
                      gain_for_live=[stats(x) for x in (area(k)-area('live')).T])
        out[t]=z
    def priced(k,n):
        def one(r):
            a=r['out'][k]
            return a['loss'][n.bit_length()-2 if n else -1][0]+.003*(n or len(a['ids']))
        return np.mean([[one(r[t]) for t in types] for r in rows],axis=1)
    halt=priced('halt',0)
    charged={(k,n):priced(k,n) for k,n in product(['live',*ordinary],[2,4,8])}
    stop={'loss_with_price':float(halt.mean()),'comparisons':{},'avg_purchases':{}}
    for t in types:
        stop['avg_purchases'][t]=float(np.mean([len(r[t]['out']['halt']['ids']) for r in rows]))
    for (k,n),v in charged.items():
        stop['comparisons'][f'{k}{n}']=dict(cost=float(v.mean()),gain_for_halt=stats(v-halt))
    out['stop']=stop
    out['seconds']={k:sum(r['ms'] for r in load('vs_'+k,8 if k=='dev' else 24))/1000 for k in ['train','dev','exam']}
    out['seconds']['exam_all']=sum(r[t]['ms'] for r in rows for t in types)/1000
    out['seconds']['exam_history']=sum(r['ms'] for r in load('utilitybase'))/1000
    out['seconds']['practice_all']=json.load(open('value_weights.json'))['seconds']
    out['seconds']['limit_practice']=json.load(open('value_stop.json'))['seconds']
    out['seconds']['dev_all']=sum(r['ms'] for r in load('value_dev',8))/1000
    return out
if __name__=='__main__':
    print(json.dumps(report(load('value_test')),indent=1,allow_nan=False))
