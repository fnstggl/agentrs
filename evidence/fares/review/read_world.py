"""Independent ticket ledger, source stream, eligibility and diagnostic separators."""
from pathlib import Path
import gzip
import hashlib
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parents[1]
FIRST=1224800
KINDS=('Keep','Reverse','Waiver','Issue','Extend')
CASES=[(g,k) for g in range(FIRST,FIRST+8) for k in KINDS]
DEFAULT=[0,0,[]]
OPEN=[[3]*8,[3,0]*4]


def require(cond,why='receipt mismatch'):
    if not cond:
        raise ValueError(why)


def binary(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v if type(v)is bytes else binary(v)).hexdigest()


def archive(root,name):
    rows=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    require([(r['g'],r['k'])for r in rows]==CASES,'membership')
    return rows


def eligible(*fees):
    for v in fees:
        require(set(v)=={'cpu','wall','kib'} and type(v['kib'])is int and v['kib']>0)
        require(all(type(v[k])in (float,int) and math.isfinite(v[k]) and v[k]>=0 for k in ('cpu','wall')))
    return sum(v['cpu']for v in fees)<=5. and max(v['kib']for v in fees)<=524288


def labels(s):
    require(type(s)is list and len(s)==3)
    m,b,a=s
    require(type(m)is type(b)is int and type(a)is list and 0<=m<=3)
    require(1<=b<=23 if m==1 else b==0)
    y=np.zeros(24,'i8')
    if m<2:
        require(not a)
        return y
    require(len(a)==4 and all(type(g)is list and len(g)==6 for g in a))
    h=sum(a,[])
    require(all(type(i)is int for i in h)and sorted(h)==list(range(24)))
    require(a==sorted(sorted(g)for g in a),'group convention')
    y[h]=np.repeat(range(4),6)
    return y


def world(g,k):
    require(k in KINDS)
    rng=np.random.default_rng(g)
    b=int(rng.integers(1,24))
    flip=(-1)**int(rng.integers(2))
    groups=sorted(sorted(z)for z in rng.permutation(24).reshape(4,6).tolist())
    if k in KINDS[:2]:return [0,0,[]],(-1 if k=='Reverse' else 1)
    if k=='Waiver':return [1,b,[]],flip
    return [2+int(k=='Extend'),0,groups],flip


def goals(g):
    r=np.random.default_rng([61210,g])
    independent=r.integers(24,size=(256,12))*4+r.integers(1,5,size=(256,12))-1
    choices=r.integers(24,size=(256,16))
    gaps=r.integers(1,4,size=(256,16))
    sources=np.maximum.accumulate((r.random((256,16))>=.40)*np.arange(16),axis=1)
    return independent,4*np.take_along_axis(choices,sources,axis=1)+gaps-1


def noise(g):
    r=np.random.default_rng([61209,g])
    return np.where(r.random(32)<.10,r.integers(1,9,size=32),0)


def scalar(s,w):
    """Literal ledger of issue timestamps or reset timestamps."""
    labels(s)
    law,b,classes=s
    time=0
    expiry={}
    bill=0
    for t in w:
        require(type(t)is int and 0<=t<96)
        i,h=divmod(t,4)
        time+=h+1
        if law<2:
            charge=law==0 or i!=b
        else:
            k=next(j for j,group in enumerate(classes)if i in group)
            charge=time>expiry.get(k,-1)
            if charge or law==3:
                expiry[k]=time+3
        bill+=int(charge)
    return bill


def clean(s,x,history=False):
    u=np.asarray(x)
    require(u.ndim==2 and u.dtype.kind in 'iu' and u.size and u.min()>=0 and u.max()<96)
    route=labels(s)
    mode,b,_=s
    n=len(u)
    times=np.cumsum(u.astype('i8')%4+1,axis=1)
    index=np.arange(n)
    group=np.full((n,4),-10,'i8')
    result=[]
    states=[]
    for k,t in zip((u//4).T,times.T,strict=True):
        if mode<2:
            charge=np.ones(n,bool) if mode==0 else k!=b
        else:
            g=route[k]
            old=group[index,g]
            charge=(t-old)>3
            group[index,g]=np.where(charge|(mode==3),t,old)
        result.append(charge)
        if history:
            states.append(np.minimum(3,t[:,None]-group))
    bill=np.cumsum(np.array(result).T,axis=1)
    return (bill,states)if history else bill[:,-1]


def displayed(g,s,sign,x):
    require(sign in (-1,1))
    return sign*((clean(s,x)+noise(g)[:len(x)])%9)


def losses(y,v):
    return np.minimum(4,np.abs(np.asarray(y,dtype='i8')-np.asarray(v,dtype='i8')))


def fit(raw,y):
    u=np.asarray(raw,dtype='i8')
    require(len(y)>0 and u.shape==(len(y),))
    errors=[int(losses(y,u*p).sum())for p in (1,-1)]
    return (1 if errors[0]<=errors[1] else -1),errors


def witness(s,t,opposite=False):
    """A shortest distinguishing token stream, also distinguishable after padding."""
    a,b=labels(s),labels(t)
    if not opposite and s==t:return []
    if opposite:
        word=[3]
    elif s[0]==1 or t[0]==1:
        word=[4*(s[1]or t[1])]
    else:
        j=np.arange(24)
        same_a=(a[j,None]==a)&(s[0]>=2)
        same_b=(b[j,None]==b)&(t[0]>=2)
        if np.any(same_a!=same_b):
            i,k=map(int,np.argwhere(same_a!=same_b)[0])
            word=[4*i,4*k]
        else:
            require({s[0],t[0]}=={2,3}and s[2]==t[2])
            word=[0,1,1]
    for w in (word,word+[3]*(8-len(word))):
        require(scalar(s,w)!=(-1 if opposite else 1)*scalar(t,w))
    return word


def targets(g,s,sign):
    streams=goals(g)
    clean_prices=[sign*clean(s,x)for x in streams]
    return streams,np.hstack(clean_prices),sha([[x.tolist(),y.tolist()]for x,y in zip(streams,clean_prices)])
