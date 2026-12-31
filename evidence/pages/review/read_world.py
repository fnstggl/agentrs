"""Independent formatter, measured levels and clean equivalence certificates."""
from functools import lru_cache
from pathlib import Path
import gzip
import hashlib
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parents[1]
FIRST=1221600
KINDS=('Keep','Reverse','Marker','Neighbor','Header')
CASES=[(g,k)for g in range(FIRST,FIRST+8)for k in KINDS]
D01=[0,0,[]]
OPEN=[[0]*6,[7]*6]
POINTS=5888


def require(cond,why='readback mismatch'):
    if not cond:
        raise ValueError(why)


def binary(z):
    return json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(z):
    return hashlib.sha256(z if type(z)is bytes else binary(z)).hexdigest()


def archive(root,name):
    data=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    require([(r['g'],r['k'])for r in data]==CASES,'membership')
    return data


def eligible(*costs):
    for t in costs:
        require(set(t)=={'cpu','wall','kib'}and type(t['kib'])is int and t['kib']>0)
        require(all(math.isfinite(t[k])and t[k]>=0 for k in ('cpu','wall')))
    return sum(c['cpu']for c in costs)<=5. and max(c['kib']for c in costs)<=524288


def validate(s):
    require(type(s)is list and len(s)==3)
    m,b,groups=s
    require(type(m)is type(b)is int and m in range(4)and type(groups)is list)
    require(b in range(1,28) if m==1 else b==0)
    if m<2:
        require(not groups)
        return np.zeros(28,dtype='i8')
    require(len(groups)==4 and all(type(t)is list and len(t)==7 for t in groups))
    keys=sum(groups,[])
    require(all(type(c)is int for c in keys)and sorted(keys)==list(range(28)))
    require(groups==sorted(sorted(g)for g in groups))
    a=np.empty(28,dtype='i8')
    a[keys]=np.repeat(np.arange(4),7)
    return a


def world(g,k):
    require(k in KINDS)
    r=np.random.default_rng(g)
    b=int(r.integers(1,28))
    sign=int(r.integers(2))
    groups=sorted(sorted(z)for z in r.permutation(28).reshape(4,7).tolist())
    if k in KINDS[:2]:return [0,0,[]],int(k=='Reverse')
    if k=='Marker':return [1,b,[]],sign
    return [2+int(k=='Header'),0,groups],sign


def goals(g):
    rng=np.random.default_rng([33080,g])
    iid=rng.integers(224,size=(128,24))
    val=rng.integers(224,size=iid.shape)
    fresh=rng.random(iid.shape)>=.60
    previous=np.maximum.accumulate(np.arange(24)*fresh,axis=1)
    run=8*np.take_along_axis(val//8,previous,axis=1)+val%8
    return iid,run


def perturb(g):
    return (np.random.default_rng([33079,g]).random((32,6))<.05).astype('u1')


def clean(s,x,history=False):
    z=np.asarray(x)
    require(z.ndim==2 and z.dtype.kind in 'iu'and z.size>0 and z.min()>=0 and z.max()<224)
    group=validate(s)
    m,b,_=s
    count=np.zeros(len(z),'i8')
    source=np.zeros_like(count)
    result=[]
    states=[]
    for tokens in z.astype('i8').T:
        style=tokens//8
        height=1+tokens%8
        first=count==0
        charge=group[style]!=source if m>=2 else ((style==b)&(m==1))
        total=count+height+4*(charge&~first)
        folded=total>12
        count=np.where(folded,height,total)
        if m==2:
            source=group[style]
        if m==3:
            source=np.where(first|folded,group[style],source)
        result.append(folded)
        if history:
            states.append((count,source))
    y=np.stack(result,axis=1).astype('u1')
    return (y,states)if history else y


def scalar(s,word):
    """Literal page layout with style list, independent of the compressed state."""
    validate(s)
    m,b,rows=s
    page=[]
    room=12
    bits=[]
    for v in word:
        require(type(v)is int and v in range(224))
        style,j=divmod(v,8)
        height=j+1
        gap=0
        if page:
            if m==1 and style==b:
                gap=4
            if m>=2:
                previous=page[-1 if m==2 else 0]
                if not any(style in row and previous in row for row in rows):
                    gap=4
        start=int(room<height+gap)
        if start:
            page=[]
            room=12
            gap=0
        bits.append(start)
        page.append(style)
        room-=height+gap
        require(0<=room<12)
    return bits


def fit(raw,y):
    a,b=np.ravel(raw),np.ravel(y)
    require(a.size and a.shape==b.shape and np.isin(a,(0,1)).all() and np.isin(b,(0,1)).all())
    misses=int(np.count_nonzero(a!=b))
    return int(2*misses>a.size),[misses,a.size-misses]


@lru_cache(None)
def gap_matrix(encoded):
    s=json.loads(encoded)
    keys=validate(s)
    if s[0]==1:
        return np.tile(np.arange(28)==s[1],(28,1))
    return keys[:,None]!=keys


def witness(s,t,reverse=0):
    """A shortest clean distinguishing word or empty for equivalent canonical rules."""
    validate(s)
    validate(t)
    if reverse:return [0]
    if s==t:return []
    a,b=gap_matrix(binary(s)),gap_matrix(binary(t))
    if np.any(a!=b):
        i,j=map(int,np.argwhere(a!=b)[0])
        word=[8*i+7,8*j]
    else:
        require({s[0],t[0]}=={2,3}and s[2]==t[2])
        i,j=map(int,np.argwhere(a)[0])
        word=[8*i,8*j+1,8*j+1]
    require(scalar(s,word)[-1]!=scalar(t,word)[-1])
    return word


def targets(g,s,sign):
    streams=goals(g)
    bits=[clean(s,x)^sign for x in streams]
    return streams,np.vstack(bits)[:,1:].ravel(),sha([[x.tolist(),y.tolist()]for x,y in zip(streams,bits)])
