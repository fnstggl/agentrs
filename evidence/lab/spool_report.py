"""Paired whole-history analysis. Accuracy on length 14, all-input equivalence."""
import sys,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from .context_report import read
from .decide import structural

def report(root):
    groups=defaultdict(list)
    practice=[]
    for h in range(8):
        header,*rows=read(root/f'run{h}.jsonl',21)
        practice.append(header)
        for i,(r,v) in enumerate(zip(rows,read(root/f'grade{h}.jsonl',20),strict=True)):
            k=r['kind']
            assert k==v['kind'] and r['seed']==v['seed']==61000000+h*100+i//5
            if i%5==0:prefix=r
            if k!='relabel':
                assert prefix['data'][:8]==r['data'][:8] and prefix['live']['events'][0]['seal']==r['live']['events'][0]['seal']
            groups[k].append((r,v['scores']))
    ix=np.random.default_rng(152).integers(8,size=(20000,8))
    def effect(d):
        h=d.reshape(8,4).mean(1)
        lo,hi=np.quantile(h[ix].mean(1),[.025,.975])
        return dict(mean=d.mean(),ci=[lo,hi],by_history=h.tolist())
    out={'practice':practice,'groups':{},'g2':{}}
    for k,rows in groups.items():
        assert len(rows)==32
        r,s=zip(*rows)
        result={}
        out['groups'][k]=dict(scores=result,
            retained=sum(v['live']['retained'] for v in r),
            empty=sum(not v['live']['finalists'] for v in r),
            cut=sum(bool(v['edge']) for v in r),
            matches=sum(bool(e['survivors']) for v in r for e in v['live']['events']),
            changed=sum(v['graphs']['drop']!=v['graphs']['live'] for v in r),
            widths=Counter(len(v['graphs']['live']) for v in r),
            cpu_ms={a:sum(v['bills'][a]['cpu_ns'] for v in r)/32e6 for a in r[0]['bills']})
        def array(a,n,mode):
            return np.asarray([v[a][n][mode][:2] for v in s])
        for mode in ('shared','flat'):
            z=result[mode]={}
            for a,t in s[0].items():
                z[a]={}
                for n in t:
                    x=array(a,n,mode)
                    z[a][n]=dict(accuracy=x[:,0].mean(),exact=int(sum(x[:,1])),
                        live_minus=effect(array('live',n,mode)[:,0]-x[:,0]))
            z['propagation_minus_original']=effect((array('unrestricted','16',mode)-array('original','16',mode))[:,0])
            z['refit_gain']=effect((array('live','32',mode)-array('live','16',mode))[:,0])
    changed=('short','long','splice')
    out['retention']=all(out['groups'][k]['scores'][m]['drop']['16']['live_minus']['ci'][0]>0
                         for k in ('long','splice') for m in ('shared','flat'))
    for mode in ('shared','flat'):
        def get(k,a,n):
            return out['groups'][k]['scores'][mode][a][n]
        def lb(k,a,n):
            return get(k,a,n)['live_minus']['ci'][0]
        harm=[-lb(k,'source',n) for k in ('keep','relabel') for n in ('16','32')]
        for k in changed:
            pts=('16','32')
            # Deterministic full replay matches every graph and refit.
            restart=[min([0.]+[lb(k,a,n) for a in ('restart','unrestricted','merge','drop','naive','random','original')]) for n in pts]
            library=[min(lb(k,a,n) for a in ('library','small')) for n in pts]
            edge=all(lb(k,'cut',n)>0 and get(k,'cut',n)['accuracy']<=max(get(k,a,n)['accuracy'] for a in ('library','small')) for n in pts)
            late=min(lb(k,a,'32') for a in ('depth32','free32'))
            out['g2'][k+'_'+mode]=dict(restart=restart,library=library,harm=harm,edge=edge,late=late,
                                      passed=structural(restart,library,harm,edge) and late>0)
    return out

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    print(json.dumps(report(Path(sys.argv[1])),indent=1,allow_nan=False))
