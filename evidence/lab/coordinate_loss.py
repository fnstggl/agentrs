"""Retrospective only. Localize error without using a test label in a scored decision."""
from pathlib import Path
import sys,json
import numpy as np
from .graph import check
from .coordinates import hypotheses
from .coordinate_trial import host


def inspect(s):
    X,U,Y=map(lambda k:np.array(s[k]),('basis','raw','history'))
    _,targets,z=host(s['h'],s['words'])
    groups=[hypotheses(x) for x in (U,X,z)]
    def codes(v):
        keys,P=groups[v['basis']]
        return P[keys.index(tuple(v['use']))]
    def fit(c,rows):
        i,j=np.array(rows).T
        return np.bincount(c[i],2*j-1,minlength=8)[c]>0
    Z=Y*2.-1
    gram=(Z@Z.T)/Y.shape[1]
    # Extra control: choose kernel and regularization by leave-one-out
    # on the same training block. All methods receive the past response matrix.
    kernels=[(1+gram)**d for d in (1,2,3,4)]+[np.exp((gram-1)*a) for a in (1,3,6)]
    def kernel(rows):
        i,y=np.array(rows).T
        best=None
        for ix,k in enumerate(kernels):
            for penalty in (.001,.1,1.):
                a=np.linalg.inv(k[i][:,i]+penalty*np.eye(len(i)))
                b=a@(y*2-1)
                key=(np.mean((b/a.diagonal())**2),ix,penalty)
                if best is None or key<best:
                    best=key
                    answer=k[:,i]@b>0
        return answer
    rec=[]
    for t in s['cases']:
        if t['kind'] not in ('three','switch','majority'):
            continue
        y=targets[t['kind']]
        def ceiling(c):
            return int((len(y)+abs(np.bincount(c,2*y-1)).sum())//2)
        outer=max(ceiling(c) for _,P in groups[:2] for c in P)
        truth=max(ceiling(c) for c in groups[2][1])
        check(truth==64)
        out={'basis_limit':outer/64}
        graphs=t['cap']['16']['arms']
        pairs={'live':t['rows'],'blind':t['blind']}
        hold=list(set(range(64))-{i for rows in pairs.values() for i,v in rows})
        for m in (16,32):
            for a in pairs:
                c=codes(graphs[a])
                upper=ceiling(c)
                for b,rows in pairs.items():
                    pred=fit(c,rows[:m])
                    s0=(pred==y).mean()
                    if a==b:
                        check(s0==t['cap'][str(m)]['arms'][a]['score'])
                    out[a+'_'+b+str(m)]=float(s0)
                if a=='live':
                    key=str(m)
                    out['basis_error'+key]=1-outer/64
                    out['choice_error'+key]=(outer-upper)/64
                    out['weight_error'+key]=upper/64-out['live_live'+key]
                    out['locked_ceiling']=upper/64
                    correct=kernel(t['rows'][:m])==y
                    out['cv'+key]=float(correct.mean())
                    out['cvheld'+key]=float(correct[hold].mean())
                    out['cv_gain'+key]=out['live_live'+key]-out['cv'+key]
            out['unique'+str(m)]=len({i for rows in pairs.values() for i,b in rows[:m]})
        rec.append(out)
    return {k:float(np.mean([q[k] for q in rec])) for k in rec[0]}


if __name__=='__main__':
    rows=[inspect(json.loads(f.read_text())) for f in sorted(Path(sys.argv[1]).glob('881??.json'))]
    check(len(rows)==16)
    draws=np.random.default_rng(881).integers(16,size=(20000,16))
    def interval(v):
        return [float(v.mean()),*np.quantile(v[draws].mean(1),[.025,.975]).tolist()]
    print(json.dumps(dict(rows=rows,stats={k:interval(np.array([r[k] for r in rows])) for k in rows[0]})))
