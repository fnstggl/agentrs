"""Paired history analysis for experiments with active component acquisition."""
from pathlib import Path
import json
import numpy as np
from audit_lag import lags
root=Path(__file__).resolve().parent

def read():
    H=[json.loads(l) for i in range(8) for l in (root/f'sections_{i}.jsonl').read_text().splitlines()]
    if [v['i'] for v in H]!=list(range(101400,101496)):
        raise ValueError("histories")
    return H

def summary(H,seed):
    names=['uniform','adaptive','batch']
    for h in H:
        assert list(h['out'])==names and len(h['lag'])==2
        for k,rows in h['out'].items():
            assert len(rows)==2
            for j,w in enumerate(rows):
                assert set(w)=={'own','fixed'}
                for mode,x in w.items():
                    assert len(x['loss'])==2
                    ids=[t[0] for t in x['trace']]
                    assert len(set(ids))==len(ids)==4 and all(0<=v<24 for v in ids)
                    if mode=='fixed':
                        assert [t[::3] for t in x['trace']]==[t[::3] for t in h['out']['uniform'][j]['own']['trace']]
                if j:
                    assert w['own']['trace'][0][:3]==rows[0]['own']['trace'][0][:3]
                if k=='uniform':
                    assert w['own']==w['fixed']
    n=len(H)
    ix=np.random.default_rng(seed).integers(n,size=(10000,n))
    def compare(x):
        assert x.shape==(n,) and np.isfinite(x).all()
        lo,hi=np.percentile(x[ix].mean(1),[2.5,97.5])
        omit=np.sort(x)[:-1].mean()
        return dict(gap=x.mean(),lo=lo,hi=hi,wins=int(sum(x>0)),harms=int(sum(x<0)),omit=omit,
                    passed=bool(lo>0 and omit>0))
    losses={}
    exact={}
    for mode in ['own','fixed']:
        x={k:np.array([[w[mode]['loss'] for w in h['out'][k]] for h in H]) for k in names}
        assert all(d.shape==(n,2,2) and (d>=0).all() and np.isfinite(d).all() for d in x.values())
        exact[mode]={k:sum(lags(w[mode]['tree'])==h['lag'][j] for h in H for j,w in enumerate(h['out'][k])) for k in names}
        losses[mode]=dict(mse={k:v.mean((0,1)).tolist() for k,v in x.items()},
            contrasts={k:[compare(z) for z in (x[k]-x['adaptive']).mean(1).T] for k in ['uniform','batch']},
            cases_harmed={k:(x[k]<x['adaptive']).sum((0,1)).tolist() for k in ['uniform','batch']})
    errors={k:np.array([h['errors'][k] for h in H]) for k in names}
    assert all(d.shape==(n,2) and (d>=0).all() and np.isfinite(d).all() for d in errors.values())
    counts={k:[{str(v):sum(h['meta'][j][k]==v for h in H) for v in (None,0,2,3,4)} for j in range(2)] for k in ['batch','adaptive']}
    passed=lambda m,k:all(v['passed'] for v in losses[m]['contrasts'][k])
    return dict(loss=losses,exact=exact,own_pass=passed('own','uniform') and passed('own','batch'),
                representation_pass=passed('fixed','uniform'),components={k:v.mean(0).tolist() for k,v in errors.items()},
                component_contrast={k:compare(errors[k][:,1]-errors['adaptive'][:,1]) for k in ['uniform','batch']},
                usable=counts,uniform_fits=sum(h['baselineFits'] for h in H),design_fits=sum(t['attempts'] for h in H for t in h['meta']),
                ms=sum(h['ms'] for h in H))
if __name__=='__main__':
    print(json.dumps(summary(read(),70821),indent=2))
