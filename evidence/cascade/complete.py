"""Independent full-support check for all small post-freeze inverse banks.

No production kernels evaluate the equivalence predicate. Regenerate candidate
syntax by the original inverse. Compare each to the actual law on the exact
projection of every possible sensor state. This proof is distribution-free.
"""
from functools import lru_cache
from itertools import product
from math import prod
import json
import numpy as np
from lab.graph import check
from . import host
from .choose import sha
from .invert import enumerate_programs
from .report import read


def half(n):
    q=n//2
    return q+(q%2)*(n%2)


def reachable():
    # One side. First time each (r,h) is reached, padded on the left by zero.
    reach={(0,0):()}
    while True:
        step={(2*x,half(h+2*x)):path+(x,) for (r,h),path in reach.items() for x in range(-2,3)}
        if not set(step)-set(reach):
            break
        for k,v in step.items():
            reach.setdefault(k,v)
    check(len(reach)==25 and max(map(len,reach.values()))<=5)
    return [((2*x,2*x-r,r,h),(0,)*(5-len(w))+w+(x,))
            for (r,h),w in sorted(reach.items()) for x in range(-2,3)]


def active(g):
    return set((c,m) for c,m,o in g)


def evaluate(g,start,vals):
    v=start
    for c,m,k in g:
        u=vals[c,m] if k%2==0 else -vals[c,m]
        if k>=2:
            a=v*(8+u)
            q=a//8
            v=q+((a%8>4)|((a%8==4)&(q%2==1)))
        else:
            v=v+u
        v=np.minimum(12,np.maximum(-12,v))
    return v


@lru_cache(None)
def compare(a,b):
    if a==b:
        return dict(equal=True,points=0)
    use=active(a)|active(b)
    columns=[]
    for j in range(1,5):
        modes=sorted(m for c,m in use if c==j)
        unique={tuple(vals[i] for i in modes):(vals,w) for vals,w in reachable()}
        columns.append(list(unique.values()))
    sizes=[5]+list(map(len,columns))
    total=prod(sizes)
    for i in range(0,total,65536):
        idx=np.unravel_index(np.arange(i,min(i+65536,total)),sizes)
        x=4*idx[0]-8
        table={}
        for c,m in use:
            table[c,m]=np.array([z[m] for z,w in columns[c-1]])[idx[c]]
        y=evaluate(a,x,table)
        z=evaluate(b,x,table)
        diff=np.flatnonzero(y!=z)
        if len(diff):
            q=int(diff[0])
            last=int(idx[0][q])-2
            tape=[list(row) for row in zip([0]*5+[last],*[col[k[q]][1] for col,k in zip(columns,idx[1:])])]
            check(host.response(a,0,tape)[-1]==y[q] and host.response(b,0,tape)[-1]==z[q])
            return dict(equal=False,points=min(i+65536,total),witness=tape,outputs=[int(y[q]),int(z[q])])
    return dict(equal=True,points=total)


def frozen(graph):
    return tuple(map(tuple,graph))


def verify():
    out=[]
    unique={}
    for h in range(8):
        for row in read(h):
            g=frozen(row['host'])
            for b,p in row['paths'].items():
                for n,kind in ((16,'frozen'),(32,'rebuilt')):
                    bill=p['solves'][str(n)]['inverse']
                    bank,stats=enumerate_programs(p['paid'][:n])
                    check(stats['complete'] and stats['survivors']==len(bank) and sha(bank)==bill['signature'])
                    check(row['host'] in bank)
                    key=sha([g,bank])
                    if key not in unique:
                        tests=[compare(g,frozen(k)) for k in bank]
                        # Partition the whole bank without assuming the selected syntax
                        # equals the generator. Compare all pairs for equivalence.
                        reps=[]
                        labels=[]
                        for q in bank:
                            j=next((i for i,r in enumerate(reps) if compare(frozen(q),r)['equal']),len(reps))
                            if j==len(reps):
                                reps.append(frozen(q))
                            labels.append(j)
                        unique[key]=dict(evaluated=tests,classes=len(reps),labels=labels)
                    v=unique[key]
                    correct={k:v['evaluated'][bank.index(p[kind][k])]['equal'] for k in ('inverse','vote')}
                    out.append(dict(group=h,kind=row['kind'],buyer=b,n=n,ref=key,correct=correct))
    return dict(results=out,banks=unique,reach=len(reachable()))


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True,separators=(',',':')))
