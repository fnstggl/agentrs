"""Independent reference evaluation by prefix maxima over the previous landing time."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,product
import gzip
import json
import math
import numpy as np

START=917300
LAWS=('Keep','Flip','Recode','Skip','Edit')
BUYERS=('plain','count','pairs','active')
OPEN=[[i]*12 for i in (0,1)]
PAIRS=list(combinations(range(10),2))
MATCH=np.array([[int(i in pair) for i in range(10)] for pair in PAIRS],dtype='i2')


def check(ok,why):
    if not ok:
        raise ValueError(str(why))


def pack(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sig(v):
    return sha256(v if isinstance(v,bytes) else pack(v)).hexdigest()


def read(root,stem,start=START):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check(pack(rows)==raw and [(r['g'],r['k']) for r in rows]==list(
          product(range(start,start+8),LAWS)),('archive',stem))
    return rows


def eligible(z):
    check(set(z)=={'cpu','wall','kib'} and type(z['kib']) is int and z['kib']>0 and
          all(np.isfinite(q) and q>=0 for q in z.values()),'meter')
    return z['cpu']<=5 and z['kib']<=524288


def total(*z):
    for a in z:
        eligible(a)
    return dict(cpu=sum(e['cpu'] for e in z),wall=sum(e['wall'] for e in z),
                kib=max(e['kib'] for e in z))


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def source(g,k):
    i=LAWS.index(k)
    if i<2:
        return [0,[]],1-2*i
    r=rng(g)
    p=r.integers(45,size=8).tolist()
    key=int(r.integers(1,10))
    h=1-2*int(r.integers(2))
    return ([key,[]] if i==2 else [[i-3]*8,p]),h


def noise(g):
    draw=rng(g+100000).integers(4,size=(32,12))
    return np.array([-1,0,0,1],dtype='i2')[draw]


@lru_cache(maxsize=8)
def goals(g):
    r=rng(g+200000)
    x=r.integers(10,size=(256,22))
    copy=r.random(x.shape)<.2
    keep=np.where(copy,0,np.arange(22))
    # Positions copy the most recent unmodified source, defaulting to position zero.
    return np.take_along_axis(x,np.maximum.accumulate(keep,axis=1),axis=1)


def valid(spec):
    check(type(spec) is list and len(spec)==2,'syntax')
    kind,p=spec
    check(type(p) is list and ((p==[] and type(kind) is int and 0<=kind<10) or
          (type(kind) is list and len(p)==len(kind)==8 and
           all(type(v) is int and 0<=v<45 for v in p) and all(type(v) is int and v in (0,1)
           for v in kind))),'reference')


def batch(costs,indices,x):
    """Evaluate B proposed paths across N words using one cumulative maximum per stage."""
    p=np.asarray(indices)
    fees=np.broadcast_to(np.asarray(costs,dtype='i2'),p.shape)
    a=np.asarray(x)
    ticks=np.arange(1,a.shape[1]+1,dtype='i2')
    last=np.zeros((len(p),*a.shape),dtype='i2')
    for price,slot in zip(fees.T,p.T,strict=True):
        diagonal=np.empty_like(last)
        diagonal[:,:,0]=0
        diagonal[:,:,1:]=last[:,:,:-1]
        diagonal+=MATCH[slot[:,None,None],a]
        np.maximum(last,diagonal,out=last)
        offset=price[:,None,None]*ticks
        last+=offset
        np.maximum.accumulate(last,axis=2,out=last)
        last-=offset
    return last


def simulate(spec,x):
    valid(spec)
    kind,p=spec
    a=np.asarray(x)
    check(a.ndim==2 and a.dtype.kind in 'iu' and 0<=a.min() and a.max()<10,'order')
    if not p:
        return (a==kind).astype('i2')
    return batch(kind,[p],a)[0]


def stats(raw,y):
    """Minimize squared error first, direct sign on ties. Also profile noisy support."""
    y=np.asarray(y,dtype=np.int32)
    sign=np.where((raw*y).sum(axis=(1,2))<0,-1,1)
    error=np.abs(sign[:,None,None]*raw-y)
    return sign,(error*error).sum((1,2)),(error>1).sum((1,2)),(error==0).sum((1,2))


def separator(first,second):
    """Produce a 12-key script, or None for equal homogeneous specifications."""
    if first==second:
        return None
    a,p=first
    b,q=second
    if not p or not q:
        word=[a if not p else b]*12
        if p or q:
            # The indicator is one on repetition, while a structural count can
            # also be one. Use a symbol with a positive count outside its key.
            stroke=next(v for z in (p or q) for v in PAIRS[z] if v!=word[0])
            word=[stroke]*12
    else:
        check(len(set(a))==len(set(b))==1,'homogeneous separation')
        count=MATCH[p].sum(0)
        other=MATCH[q].sum(0)
        dif=np.flatnonzero(count!=other)
        if len(dif):
            stroke=min(map(int,dif),key=lambda j:(min(count[j],other[j]),j))
            word=[stroke]*12
        elif p!=q:
            word=[min(set(PAIRS[u])-set(PAIRS[v])) if u!=v else PAIRS[u][0]
                  for u,v in zip(p,q,strict=True)]
            word+=[min(set(range(10))-set(PAIRS[q[-1]]))]*4
        else:
            word=[PAIRS[u][0] for u in p]+[min(set(range(10))-set(PAIRS[p[-1]]))]*4
    check(np.any(simulate(first,[word])!=simulate(second,[word])),'separator')
    return word
