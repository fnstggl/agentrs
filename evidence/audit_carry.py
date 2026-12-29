"""Reconstruct the locked transfer contrasts, preserving matches across worlds."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).parent
ARMS=['live','cell','type','replay','none','wrong','straight']
WORLDS=['straight','bend','ripple']
def read():
    return [json.loads(s) for i in range(3) for s in (ROOT/f'carry_{i}.jsonl').read_text().splitlines()]

def verify(data):
    assert [h['i'] for h in data]==list(range(93500,93524))
    splits=json.loads((ROOT/'carry_splits.json').read_text())
    assert [q['i'] for q in splits]==[d['i'] for d in data]
    for d,meta in zip(data,splits):
        assert len(d['tests'])==len(d['trace'])==3
        for t in d['trace']:
            assert len(t)==4
            for q in t:
                assert .03999<=q['curved']<=.96001 and 1<=q['effective']<=2592.00001
                assert 1<=q['unique']<=16
        for t in d['tests']:
            assert len(t)==3
            for q in t:
                assert set(q)==set(ARMS)
                for loss,p,n in q.values():
                    assert 0<=loss<np.inf and 0<=p<=1.000001 and type(n)==int and 0<=n<=16
                    if meta['splits'][1]: assert abs(n-16*p)<=.500001
                    else: assert n==0

def analyze(data):
    verify(data)
    ix=np.random.default_rng(92237).integers(24,size=(10000,24))
    def stat(gap):
        assert gap.shape==(24,)
        lo,hi=np.quantile(gap[ix].mean(1),[.025,.975])
        omit=np.sort(gap)[:-1].mean()
        return dict(gain=gap.mean(),low=lo,high=hi,wins=int((gap>0).sum()),omit=omit,
                    worst=[int(93500+gap.argmin()),gap.min()],best=[int(93500+gap.argmax()),gap.max()],
                    passed=bool(lo>0 and omit>0))
    results={}
    D={k:np.array([[[s[k] for s in t] for t in d['tests']] for d in data]) for k in ARMS}
    for j,name in enumerate(WORLDS+['all']):
        X={k:v[:,j] if j<3 else v.mean(1) for k,v in D.items()}
        world={}
        for k,v in X.items():
            gap=v[:,:,0]-X['live'][:,:,0]
            world[k]=dict(mse=list(v[:,:,0].mean(0)),curved=list(v[:,:,1].mean(0)),
                          gain=[stat(gap[:,t]) for t in range(3)],late=stat(gap[:,2]-gap[:,0]),
                          reduction=stat(v[:,0,0]-v[:,2,0]))
        results[name]=world
    results['transfer']=all(results['all'][k]['gain'][1]['passed'] for k in ['none','wrong','type','replay'])
    results['subcell']=results['transfer'] and results['all']['cell']['gain'][1]['passed']
    results['prior']={k:np.array([[[s[k] for s in t] for t in d['trace']] for d in data]).mean(0).tolist()
                      for k in ('curved','effective','unique')}
    results['sec']=sum(d['ms'] for d in data)/1000
    return results
if __name__=='__main__':
    print(json.dumps(analyze(read()),indent=1,allow_nan=False))
