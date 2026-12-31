"""Jointly score whole workflows against all paid destinations and possible offsets."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from .records import CACHE,require,digest,canonical
from itinerary import port


@lru_cache(None)
def native():
    lib=ct.CDLL(str(CACHE/'walk.so'))
    lib.match.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
    lib.match.restype=None
    return lib


def score(x,y,words):
    w=np.ascontiguousarray(words,np.uint8)
    require(w.shape==(len(w),10) and w[:,0].max()<=1 and w[:,1:].max()<30,'word')
    z=np.zeros((len(w),4),dtype=np.int32)
    native().match(len(x),len(w),x.ctypes.data,y.ctypes.data,w.ctypes.data,z.ctypes.data)
    require((z.sum(axis=1)==2*len(x)).all(),'votes')
    return z


def basics(x,y):
    b=x[:,1].astype(int)
    root=(b[:,0,None]+np.arange(2))%4
    rows=[root]+[b[np.arange(len(b))[:,None],1+4*j+root] for j in range(6)]+[np.zeros_like(root)]
    return [np.bincount(((y.astype(int)-f)%4).ravel(),minlength=4).tolist()for f in rows]


def bank(seed):
    draws=np.random.default_rng(seed).integers(30,size=(2048,9)).tolist()
    return [(u,*row) for row in draws for u in range(2)]


def changes(items,seen):
    output=[]
    for w in items:
        for j in range(1,10):
            for alt in range(30):
                if alt!=w[j]:
                    v=w[:j]+(alt,)+w[j+1:]
                    if v not in seen:
                        seen.add(v)
                        output.append(v)
        v=(1-w[0],)+w[1:]
        if v not in seen:
            seen.add(v)
            output.append(v)
    return output


def solve(pages,replies,method):
    port.check(pages,replies)
    if method=='old':
        return [0,[]],dict(trials=1)
    x=np.array(pages,np.uint8)
    y=np.array(replies,np.uint8)
    fixed=basics(x,y)
    i=int(np.argmax(np.max(fixed,axis=1)))
    answer=[-1,[]] if i==7 else [0,[i-1] if i else []]
    peak=max(fixed[i])
    log=dict(trials=8,controls=fixed)
    if method=='constant':
        return [-1,[]],log
    if method=='one':
        return answer,log
    require(method in ('library','random','climb'),'approach')
    seed=374019+len(x) if method=='random' else 767952
    words=bank(seed)
    seen=set(words)
    log.update(seed=seed,rounds=[],duplicates=len(words)-len(seen))
    best=[]
    for step in range(9 if method=='climb' else 1):
        if not words:
            break
        z=score(x,y,words)
        log['trials']+=len(words)
        rank=z.max(axis=1)
        ix=np.argsort(-rank,kind='stable')[:8]
        newest=[(int(rank[j]),words[j]) for j in ix]
        best=sorted(best+newest,key=lambda item:-item[0])[:8]
        log['rounds'].append(dict(n=len(words),votes=digest(z.astype('<i4').tobytes()),best=best))
        if peak<best[0][0]:
            peak,w=best[0]
            answer=[w[0],list(w[1:])]
        if peak==2*len(x) or method!='climb' or step==8:
            break
        words=changes([w for _,w in best],seen)
    return answer,log
