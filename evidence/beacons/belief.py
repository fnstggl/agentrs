"""Likelihood from public causal responses. Keep counts before floating reduction."""
from functools import lru_cache
from itertools import combinations,permutations
import numpy as np
from .records import require,digest

PAIRS=np.array(list(combinations(range(10),2)))
LEFT,RIGHT=PAIRS.T
INDEX=np.zeros((10,10),np.uint8)
INDEX[LEFT,RIGHT]=INDEX[RIGHT,LEFT]=np.arange(45)
N=181440


def encode(p):
    out=np.empty_like(p,dtype=np.uint8)
    out[np.arange(len(p))[:,None],p]=INDEX[np.roll(p,1,1),np.roll(p,-1,1)]
    return out


@lru_cache(None)
def rings():
    it=((0,*p) for p in permutations(range(1,10)) if p[0]<p[-1])
    p=np.fromiter(it,dtype=(np.uint8,10),count=N)
    table=encode(p)
    table.flags.writeable=False
    return table


def subset(seed):
    r=np.random.default_rng(seed)
    return encode(np.argsort(r.random((2048,10)),axis=1))


def origins(x,y):
    # Work in public cells only. The lookup uses the previous time at
    # each site, even when the current poll overwrites the same value.
    key=np.asarray(x,dtype=np.int16)//2
    order=np.arange(key.shape[1],dtype=np.int16)+1
    stamps=np.where(key[:,:,None]==np.arange(10),order[None,:,None],0)
    before=np.maximum.accumulate(np.pad(stamps,((0,0),(1,0),(0,0))),axis=1)[:,:-1]
    values=np.take_along_axis(np.pad(np.asarray(y,np.int16),((0,0),(1,0)))[:,:,None],before,1)
    return key,before,values


def statistics(x,y):
    key,at,val=origins(x,y)
    first,second=val[:,:,LEFT],val[:,:,RIGHT]
    recent=np.where(at[:,:,LEFT]>at[:,:,RIGHT],first,second)
    signals=np.stack((recent,first*second))
    observed=(np.asarray(x)%2*2-1)*y
    hit=signals*observed[None,:,:,None]
    counts=np.empty((2,10,45,2),dtype=np.int16)
    for j in range(10):
        z=hit[:,key==j,:]
        counts[:,j,:,0]=(z>0).sum(axis=1)
        counts[:,j,:,1]=(z<0).sum(axis=1)
    total=(observed==1).sum()
    raw=[total]+[total-observed[key==j].sum() for j in range(10)]
    return counts,np.array(raw,dtype=np.int16),key.size


def posterior(table,stats):
    counts,raw,n=stats
    size=len(table)
    # A strong positive is three times as likely as a negative,
    # while a neutral contributes a factor of two in either case.
    matches=np.zeros((2,size,2),dtype=np.int16)
    for j in range(10):
        matches+=np.take(counts[:,j],table[:,j],axis=1)
    likelihood=np.exp2(matches*np.log2(3.)-matches.sum(2)[:,:,None])
    structural=likelihood/(2*size)
    signs=np.exp2(np.stack((raw,n-raw),axis=1)*np.log2(3.)-n)
    signs[1:]/=20
    scale=signs.sum()+structural.sum()
    return signs/scale,structural/scale


def rows(r,code):
    return [-1,[[int(LEFT[q]),int(RIGHT[q]),code] for q in r]]


def top(table,weights,method):
    w,z=weights
    if method=='keys':
        return [(int(w.max(1).argmax())-1)%11,[]]
    cases=np.r_[w[0],w[1:].sum(),z.sum(axis=(1,2))]
    if method=='peak':
        cases=np.r_[w[0],w[1:].max(),z.max(axis=(1,2))]
    c=int(cases.argmax())
    if c<=1:
        return [10,[]]
    if c==2:
        return [int(w[1:].sum(1).argmax() if method!='peak' else w[1:].max(1).argmax()),[]]
    j=int(z[c-3].max(1).argmax())
    return rows(table[j],c-2)


def marginal(table,weights):
    _,p=weights
    return np.array([[[np.bincount(table[:,k],w,minlength=45) for k in range(10)]
                     for w in z.T] for z in p])


def evidence(table,weights):
    w,z=weights
    groups=np.r_[w[0],w[1:].sum(),z.sum(axis=(1,2))]
    require(abs(groups.sum()-1)<1e-9,'posterior')
    return dict(cases=groups.tolist(),peak=float(max(w.max(),z.max())),cycles=len(table),
                assignments=digest(table.tobytes()))
