"""Privileged finite-state reference and an input-binding search.

The conventional rival knows both services, the distribution of macros
and the commissioning design, but sees no true bindings. Build predictive
states by probing the public library functions on ordinary characters.
"""
from itertools import permutations,product
from collections import Counter
import numpy as np
from .host import read,A

ALPH=('x',',','"',chr(92),"'")
CORE=('x',',x','"',chr(92))
def distill(kind,depth=3):
    tests=[''.join(q) for j in range(depth+1) for q in product(ALPH,repeat=j)]
    cache={}
    def sig(p):
        for k in tests:
            if p+k not in cache:cache[p+k]=read(kind,p+k)
        return tuple(cache[p+k] for k in tests)
    reps=['x']
    initial=sig('x')
    index={initial:0}
    states=[]
    for p in reps:
        row=[]
        for x in ALPH:
            h=sig(p+x)
            if h not in index:
                index[h]=len(reps)
                reps.append(p+x)
            row.append(index[h])
        states.append(row)
    return np.asarray(states),np.array([v[0] for v in index]),len(cache)

def monoid(kind):
    t,y,bill=distill(kind)
    def key(s):
        z=np.arange(len(y))
        for c in s:z=t[z,ALPH.index(c)]
        return tuple(z)
    fixed=[key(s) for s in CORE]
    mass=Counter(key(''.join(w)) for n in range(1,5) for w in product(ALPH,repeat=n) if ''.join(w) not in CORE)
    keys=list(mass)
    transforms=np.array(fixed+keys)
    m=np.array(list(mass.values()),np.int64)
    weight=m[:,None]*m[None,:]-np.diag(m)
    i,j=np.nonzero(weight)
    return dict(T=transforms,Y=y,mass=weight[i,j],pairs=np.stack((i+4,j+4),1),calls=bill,
                raw=t)

def bind(schema,data,old):
    # Old exposes separator. Initial data identifies x.
    u=next(a for a in range(A) if old[0][a][0]==0)
    ordinary=set(x for w,y in data[:8] for x in w)-{u}
    if len(ordinary)!=1:raise ValueError('commissioning')
    v=ordinary.pop()
    other=sorted(set(range(A))-{u,v})
    T,Y=schema['T'],schema['Y']
    pairs=schema['pairs']
    viable=[]
    work=Counter()
    for a,b,c,d in permutations(other):
        layouts=np.empty((len(pairs),A),int)
        layouts[:,v]=0;layouts[:,u]=1;layouts[:,a]=2;layouts[:,b]=3
        layouts[:,c]=pairs[:,0];layouts[:,d]=pairs[:,1]
        live=np.arange(len(pairs))
        work['programs']+=len(live)
        for w,y in data[8:]:
            h=np.zeros(len(live),int)
            for x,z in zip(w,y):
                h=T[layouts[live,x],h]
                work['steps']+=len(h)
                use=Y[h]==z
                live=live[use];h=h[use]
                if not len(live):break
            if not len(live):break
        for i in live:
            table=T[layouts[i]].T
            viable.append((int(schema['mass'][i]),table,Y))
    return viable,work

def graphs(viable):
    for mass,H,Y in viable:
        yield mass,[[(int(Y[j]),int(j)) for j in row] for row in H]

def predict_all(schema,ws):
    T,Y=schema['raw'],schema['Y']
    for w in ws:
        i=0
        for x in w:i=T[i,ALPH.index(x)]
        yield int(Y[i])
