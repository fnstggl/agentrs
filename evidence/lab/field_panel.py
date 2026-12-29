"""Frozen G2 development panel. One parameter fit per independent history."""
import json,sys
from pathlib import Path
import numpy as np
from .fieldgate import run,practice
from .decide import structural
from .graph import check

KINDS=('compound','nested','keep','relabel')
CONTROLS=('fixed','mask','plain','blind','diverse','shuffle','restart','extra','library',
          'random','uniform','cache','clear','merge','reconstruct','edge','restore')
HISTORIES=range(8)
COUNT=16


def group(i,dest):
    check(i in HISTORIES)
    params,fit,bill=practice(310+i)
    for kind in KINDS:
        file=Path(dest)/f'pg2_{i}_{kind}.jsonl'
        with file.open('x') as stream:
            for j in range(COUNT):
                r=run(760000+i*100+j,kind,params)
                print(json.dumps(r,separators=(',',':')),file=stream,flush=True)
    return dict(history=i,fit=fit,practice=bill)


def panel(root):
    rng=np.random.default_rng(152)
    sample=rng.integers(8,size=(20000,8))
    result={}
    def bounds(a):
        return [float(a.mean()),*np.quantile(a.mean(1)[sample].mean(1),(.025,.975)).tolist()]
    harm=[]
    for kind in KINDS:
        groups=[]
        for i in HISTORIES:
            with (Path(root)/f'pg2_{i}_{kind}.jsonl').open() as f:
                rs=list(map(json.loads,f))
            check([r['seed'] for r in rs]==[760000+i*100+j for j in range(COUNT)])
            for r in rs:
                check(r['kind']==kind and r['live']==r['restore']==r['reconstruct'])
                check(r['work']['live']['attempted']==r['work']['restart']['attempted']==1280)
                check(len(r['log'])==len(r['path']) and r['purchases']<=8)
            groups.append(rs)
        def arr(fn):
            return np.asarray([[fn(r) for r in g] for g in groups],float)
        s=dict(start=bounds(arr(lambda r:r['initial'])),buys=bounds(arr(lambda r:r['purchases'])),
               changes=bounds(arr(lambda r:len(r['edits'])>0)))
        result[kind]=s
        for k in ('16','32'):
            q={a:arr(lambda r:r[a]['q'+k]) for a in ('live',)+CONTROLS}
            same={a:float(arr(lambda r:r[a]['hash']==r['live']['hash']).mean()) for a in CONTROLS}
            exact={a:float(arr(lambda r:r[a]['e'+k]).mean()) for a in q}
            delta={a:bounds(q['live']-q[a]) for a in CONTROLS}
            s[k]=dict(mean={a:float(v.mean()) for a,v in q.items()},exact=exact,
                      delta=delta,same_graph=same,late=bounds(q['live']-arr(lambda r:r['live']['q16'])),
                      histories=q['live'].mean(1).tolist())
            if kind in ('keep','relabel'):
                harm.append(max(-delta[a][1] for a in ('fixed','restart','library','extra','uniform','merge')))
    for kind in KINDS[:2]:
        z=[result[kind][k]['delta'] for k in ('16','32')]
        restart=[min(d[n][1] for n in ('restart','extra','uniform','merge')) for d in z]
        library=[d['library'][1] for d in z]
        edge=all(d['edge'][1]>0 and d['edge'][0]>=d['library'][0] for d in z)
        result[kind]['meets']=structural(restart,library,harm,edge)
    result['verdict']='pass' if all(result[k]['meets'] for k in KINDS[:2]) else 'fail'
    result['upper_harm']=harm
    return result


if __name__=='__main__':
    if len(sys.argv)>2:
        print(json.dumps(group(int(sys.argv[2]),sys.argv[1])))
    else:
        print(json.dumps(panel(sys.argv[1]),indent=2))
