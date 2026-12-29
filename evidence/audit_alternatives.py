"""Audit all archived alternatives, paired by history, with fixed-ID checks."""
from pathlib import Path
import json
import numpy as np
from audit_lag import lags
root=Path(__file__).parent
names=['full','repeat','rotate','covariance','repair']
def read():
    rows=[json.loads(v) for j in range(12) for v in (root/f'alternatives_{j}.jsonl').read_text().splitlines()]
    if [h['i'] for h in rows]!=list(range(104200,104296)):
        raise ValueError('missing or repeated history')
    for h in rows:
        assert h['shape']==('wave' if h['i']%2 else 'arc') and list(h['out'])==names
        assert len(h['lag'])==2 and all(x!=y for x,y in zip(*h['lag']))
        for k,a in h['out'].items():
            assert len(a)==2
            for j,p in enumerate(a):
                assert (p['fixed'] is not None)==(k in ('covariance','repair'))
                if p['fixed']:
                    assert [v[::3] for v in p['fixed']['trace']]==[v[::3] for v in h['out']['full'][j]['own']['trace']]
                for entry in filter(None,p.values()):
                    assert len(entry['loss'])==2 and np.isfinite(entry['loss']).all() and min(entry['loss'])>=0
                    assert 0<=entry['variant']<(1 if k in ['repair','full'] else 9)
                    trace=entry['trace']
                    assert len(trace)==len(set(v[0] for v in trace))==4
                    assert np.isfinite(trace).all() and all(len(v)==4 and 0<=v[0]<24 for v in trace)
            assert a[0]['own']['trace'][0][:3]==a[1]['own']['trace'][0][:3]
    return rows
def boot(n,seed):
    ix=np.random.default_rng(seed).integers(n//2,size=(10000,2,n//2))
    ix=np.hstack([ix[:,0]*2,ix[:,1]*2+1])
    def pair(d):
        assert d.shape==(n,) and np.isfinite(d).all()
        lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
        omit=np.sort(d)[:-1].mean()
        arc,wave=d[::2].mean(),d[1::2].mean()
        return dict(mean=d.mean(),lo=lo,hi=hi,omit=omit,arc=arc,wave=wave,
                    wins=int(sum(d>0)),harms=int(sum(d<0)),passed=bool(min(lo,arc,wave,omit)>0))
    return pair
def audit(rows):
    pair=boot(len(rows),31768)
    summaries={}; raw={}
    for k,path in [(k,'own') for k in names]+[('repair','fixed'),('covariance','fixed')]:
        name=k if path=='own' else k+'_fixed'
        r=[(e[path],h['lag'][b]) for h in rows for b,e in enumerate(h['out'][k])]
        x=np.array([e['loss'] for e,_ in r]).reshape(len(rows),2,2)
        raw[name]=x.mean(1)
        summaries[name]=dict(mean=x.mean((0,1)).tolist(),median=np.median(x.mean(1),0).tolist(),
            exact=sum(lags(e['tree'])==delay for e,delay in r),alternative=sum(e['variant']!=0 for e,_ in r))
    pairs=[(a,'covariance') for a in ['full','repeat','rotate']]+[('full',b) for b in ['repair','repair_fixed','covariance_fixed','repeat']]
    tests={a+' minus '+b:[pair(d) for d in (raw[a]-raw[b]).T] for a,b in pairs}
    good=lambda key:all(t['passed'] for t in tests[key])
    return dict(loss=summaries,tests=tests,ms=sum(h['ms'] for h in rows),
        covariance=all(good(a+' minus covariance') for a in ['full','repeat','rotate']),
        repair=good('full minus repair') and good('full minus repair_fixed'))
if __name__=='__main__':
    print(json.dumps(audit(read()),indent=2))
