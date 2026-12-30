"""Predeclared paired contrasts plus descriptive checks on probe use."""
import numpy as np
from pathlib import Path
from collections import defaultdict
from .context_report import read
import sys,json

def report(root):
    groups=defaultdict(list)
    for h in range(20,28):
        header,*rows=read(root/f'probe{h}.jsonl',21)
        assert header['history']==h
        for i,(r,z) in enumerate(zip(rows,read(root/f'grade{h}.jsonl',20),strict=True)):
            k=r['kind']
            assert z['kind']==k and z['seed']==r['seed']==62400000+100*h+i//5
            if i%5==0:base=r['arms']
            for a,v in r['arms'].items():
                if k!='relabel':
                    assert base[a]['events'][0]['seal']==v['events'][0]['seal']
                assert r['arms']['target']['data'][:8]==v['data'][:8]
            groups[k].append((r,z['scores']))
    ix=np.random.default_rng(152).integers(8,size=(20000,8))
    def paired(x,y):
        d=(x-y).reshape(8,4,2).mean(1)
        l,u=np.quantile(d[ix].mean(1),[.025,.975],axis=0)
        return dict(delta=d.mean(0).tolist(),lower=l.tolist(),upper=u.tolist(),history=d.tolist())
    out={}
    for k,rows in groups.items():
        rr,ss=zip(*rows)
        out[k]=dict(scores={},buyer={})
        for a in rr[0]['arms']:
            runs=[z['arms'][a] for z in rr]
            out[k]['buyer'][a]=dict(selected=sum(r['bill']['selected'] for r in runs),
                cpu_ms=sum(r['bill']['cpu_ns'] for r in runs)/32e6,
                survivor_wins=sum(r['retained'] for r in runs),
                empty=sum(not r['finalists'] for r in runs),
                changed=sum(z['arms'][a]['data']!=z['arms']['target']['data'] for z in rr))
        for mode in ('shared','flat'):
            result=out[k]['scores'][mode]={}
            def array(a,n):
                return np.asarray([s[a][n][mode][:2] for s in ss])
            for a,t in ss[0].items():
                result[a]={}
                for n in t:
                    x=array(a,n)
                    y=array('target_cold' if a.endswith('_cold') else 'target',n)
                    result[a][n]=dict(accuracy=x[:,0].mean(),exact=int(x[:,1].sum()),**paired(y,x))
    def stat(k,a):
        return out[k]['scores']['shared'][a]['16']
    conditions=[stat(k,a) for a in ('random','shuffle') for k in ('long','splice')]
    passed=all(x['lower'][1]>0 and x['delta'][0]>=0 for x in conditions)
    passed &= all(min(stat('short',a)['delta'])>=-.02 for a in ('random','shuffle'))
    return dict(primary=passed,groups=out,units=['accuracy','exact_fraction'],histories=8)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    print(json.dumps(report(Path(sys.argv[1])),indent=1,allow_nan=False))
