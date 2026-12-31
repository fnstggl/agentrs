"""Projection, observations and clean-law certificates independent of the fitter."""
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
import gzip
import hashlib
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parents[1]
FIRST=1218100
KINDS=('Keep','Reverse','Lag','Wide','Deep')
CASES=[(h,k) for h in range(FIRST,FIRST+8)for k in KINDS]
OPEN=[[0]*35,[7]*35]
D01=[[0]]


def require(cond,why='invalid record'):
    if not cond:
        raise ValueError(why)


def binary(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data if isinstance(data,bytes)else binary(data)).hexdigest()


def archive(root,name):
    data=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    require([(r['g'],r['k'])for r in data]==CASES,'case membership')
    return data


def eligible(*costs):
    for t in costs:
        require(set(t)=={'cpu','wall','kib'}and type(t['kib'])is int and t['kib']>0)
        require(all(math.isfinite(t[k])and t[k]>=0 for k in ('cpu','wall')))
    return sum(c['cpu']for c in costs)<=5. and max(c['kib']for c in costs)<=524288


def validate(groups):
    require(type(groups)is list and len(groups)in (1,3,5))
    require(all(type(v)is list and len(v)in (1,3,5)for v in groups))
    ids=sum(groups,[])
    require(all(type(z)is int and 0<=z<=31 for z in ids))
    require(groups==sorted(sorted(g)for g in groups))
    require(len(ids)==len(set(ids))<=15)
    return tuple(tuple(g)for g in groups)


def world(g,k):
    require(k in KINDS)
    if k in KINDS[:2]:
        return [[0]],int(k=='Reverse')
    rng=np.random.default_rng(g)
    lag=int(rng.integers(1,32))
    flip=int(rng.integers(2))
    ages=rng.permutation(32)[:15].tolist()
    if k=='Lag':
        return [[lag]],flip
    width=5 if k=='Wide'else 3
    return sorted(sorted(ages[i:i+width])for i in range(0,15,width)),flip


def goals(g):
    rng=np.random.default_rng([91022,g])
    first=rng.integers(8,size=(64,63))
    next_values=rng.integers(8,size=first.shape)
    active=rng.random(first.shape)>=.65
    active[:,0]=True
    last=np.maximum.accumulate(active*np.arange(63),axis=1)
    return first,np.take_along_axis(next_values,last,axis=1)


def perturb(g):
    r=np.random.default_rng([91021,g])
    mask=r.random((32,4))<.05
    return np.where(mask,r.integers(1,8,size=(32,4)),0)


def clean(s,x,start=31):
    groups=validate(s)
    a=np.asarray(x)
    require(a.dtype.kind in 'iu' and a.ndim==2 and 0<=a.min() and a.max()<=7)
    require(0<=start<a.shape[1])
    u=np.pad(a,((0,0),(31,0))) if start<31 else a
    last=np.arange(start,a.shape[1])+(31 if start<31 else 0)
    med=[]
    for ages in groups:
        values=u[:,last[:,None]-ages]
        med.append(np.sort(values,axis=-1)[:,:,len(ages)//2])
    return np.sort(med,axis=0)[len(groups)//2]


def scalar(s,word,start=31):
    validate(s)
    memory=[0]*32
    result=[]
    for j,v in enumerate(word):
        require(type(v)is int and 0<=v<=7)
        memory=[v]+memory[:-1]
        vals=[sorted(memory[t]for t in group)[len(group)//2]for group in s]
        if j>=start:
            result.append(sorted(vals)[len(s)//2])
    return result


def display(x,flip):
    require(type(flip)is int and flip in (0,1))
    return (7 if flip else 0)^np.asarray(x)


def fit(raw,y):
    a,b=np.asarray(raw),np.asarray(y)
    require(a.shape==b.shape and a.size and a.dtype.kind in 'iu'and b.dtype.kind in 'iu')
    require(min(a.min(),b.min())>=0 and max(a.max(),b.max())<=7)
    loss=[int(np.count_nonzero(display(a,i)!=b))for i in (0,1)]
    return int(loss[1]<loss[0]),loss


@lru_cache(maxsize=1024)
def minimal(key):
    # For each choice of just enough winning groups, take just enough
    # leaves in each. Disjointness means none of these masks contain others.
    choices=[[sum(1<<a for a in branch) for branch in combinations(g,len(g)//2+1)]for g in key]
    return tuple(sorted(sum(parts) for sets in combinations(choices,len(key)//2+1)
                        for parts in product(*sets)))


def accepts(s,bits):
    return sum(sum(bits>>j&1 for j in g)>len(g)//2 for g in s)>len(s)//2


def witness(left,right,flip=0):
    """Return a shortest clean mismatch word, empty on all-input equivalence."""
    a,b=validate(left),validate(right)
    if flip:
        return [0]
    masks=minimal(a),minimal(b)
    if masks[0]==masks[1]:
        return []
    # Usually the first difference appears before exhausting either side.
    pool=sorted(set(masks[0])^set(masks[1]))
    for v in pool:
        if accepts(a,v)!=accepts(b,v):
            word=[(v>>j)&1 for j in reversed(range(v.bit_length()))]
            require(scalar(left,word,0)[-1]!=scalar(right,word,0)[-1])
            return word
    raise ValueError('distinct antichains with equal behavior')


def certificate(s):
    groups=validate(s)
    masks=minimal(groups)
    support=sum(s,[])
    union=0
    for m in masks:
        union|=m
    require(union==sum(1<<z for z in support))
    same=set()
    apart=set()
    for a,b in combinations(support,2):
        pair=(1<<a)|(1<<b)
        count=sum(v&pair==pair for v in masks)
        (same if any(a in u and b in u for u in s)else apart).add(count)
    if len(support)==15 and len(set(map(len,s)))==1:
        require({m.bit_count()for m in masks}=={6})
        require(len(masks)==(300 if len(s)==3 else 270))
        require(same==({60}if len(s)==3 else {54})and apart=={36})
    return dict(wins=len(masks),within=sorted(same),between=sorted(apart),sha=sha(masks))
