"""Compile recursive edits on induced access strings, transfer posterior
evidence about a subprogram only. Programs have no target simulator access."""
from itertools import permutations,product
from functools import lru_cache
import numpy as np
from grow_model import codes,encode,normalize
from lift_model import extend,mix
from lift import investigate


def transform(w,p):
    direction,delta,output=p
    q=0
    z=[]
    for value in w[::direction]:
        z.append(value^output[q])
        q=delta[2*q+value]
    return tuple(z[::direction])


def canonical(program):
    # Alphabet names are arbitrary. Compare the effects of the programs
    # under both orientations of the binary alphabet.
    def code(b):
        return tuple(tuple(i^b for i in transform(tuple(j^b for j in x),program))
                     for x in codes(2,4))
    return min(code(0),code(1))


@lru_cache(None)
def atlas():
    out={}
    for p in product((1,-1),product(range(2),repeat=4),product(range(2),repeat=2)):
        out.setdefault(canonical(p),p)
    return tuple(out.values())


@lru_cache(None)
def scans(n):
    paths=codes(2,n)
    ids={w:i for i,w in enumerate(paths)}
    for_table=[]
    for key,p in enumerate(atlas()):
        vals=set()
        for polarity in range(2):
            def f(w):
                y=transform(tuple(t^polarity for t in w),p)
                return tuple(t^polarity for t in y)
            vals.add(tuple(ids[f(w)] for w in paths))
        for v in sorted(vals):
            for_table.append((key,v,len(vals)))
    return for_table


def simplest(choices):
    # Prefer concatenating the original string to transforming it first.
    def size(a):
        (i,j,policy),f=a
        return (int(i!=0)+int(j!=0),i,j,policy)
    return (min(choices,key=size),)


@lru_cache(6)
def make(forms,depths=(2,3,4,5)):
    rows=[]
    for n in depths:
        shapes=set()
        for k,expr,obs in forms:
            if k!=2 or sum(r==0 for r,_ in expr)!=1:continue
            others=[extend(k,n,simplest(a))[0] for r,a in expr if r!=0]
            for o in obs:
                y=normalize(encode(w,n,o) for w in codes(2,n))
                shapes.add((tuple(others),y))
        if not shapes:continue
        for key,transform_column,mult in scans(n):
            for cols,y in sorted(shapes):
                for order in permutations(cols+(transform_column,)):
                    rows.append((key,order,y,1./(mult*len(shapes))))
    if not rows:raise ValueError("no usable scaffolds")
    maxlen=max(len(x[2]) for x in rows)
    T=np.zeros((len(rows),maxlen,4),np.int16)
    G=np.zeros((len(rows),maxlen),np.int8)
    size=np.empty(len(rows),int)
    prob=np.empty(len(rows))
    keys=np.empty(len(rows),int)
    for i,(key,a,y,w) in enumerate(rows):
        size[i]=n=len(y)
        T[i,:n]=np.array(a).T
        G[i,:n]=y
        prob[i]=w
        keys[i]=key
    return (T,G,size,prob/prob.sum()),keys


def merge(lib,original):
    (T,G,N,P),keys=lib
    a,b,c,d=original
    assert T.shape[1:]==a.shape[1:]
    K=len(atlas())
    bank=(np.concatenate([T,a]),np.concatenate([G,b]),np.r_[N,c],np.r_[P*K,d]/(K+1))
    return bank,np.r_[keys,np.full(len(d),K,int)]


def initial():
    return np.r_[np.full(len(atlas()),.5/len(atlas())),.5]


def bind(lib,h,shrink=.15):
    bank,keys=lib
    p=bank[-1]*(shrink*initial()[keys]+(1-shrink)*h[keys])
    return (*bank[:3],p/p.sum())


def update(lib,h,z):
    if z is None:return h
    # Mix a small uniform background for selecting probes, then recover
    # the exact likelihood by summing the original mass of survivors.
    bank,keys=lib
    ids=z[0]
    evidence=np.bincount(keys[ids],weights=bank[-1][ids],minlength=len(h))
    p=evidence*h
    return p/p.sum() if p.sum()>0 else h


def lessons(lib,runs,seed):
    h=initial()
    mem=[h]
    traces=[]
    for i,run in enumerate(runs):
        t,z,log=investigate(bind(lib,h),run,seed+i)
        h=update(lib,h,z)
        mem.append(h)
        traces.append([t,log])
    return mem,traces
