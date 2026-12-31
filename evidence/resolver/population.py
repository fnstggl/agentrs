"""Public feature laws. Nothing here reads an installation or sampled goals."""
import ctypes as ct
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
from work.route import require,digest
from .interface import validate

SUPPORT = [sum(1<<j for j in a) for a in combinations(range(10),3)]
KEYS = np.array([1023]+SUPPORT*2,dtype=np.int32)
PATCH = np.arange(len(KEYS))>120
INDEX = KEYS+1024*PATCH.astype(int)


def decode(i):
    return ['Revise' if i>=1024 else 'Choose',[j for j in range(10) if i>>j&1]]


def votes(words,keys=KEYS,patch=PATCH):
    # Batch two delayed registers. Cache neither assignments nor outcomes between calls.
    tokens = np.full((len(words),max(map(len,words))),20,dtype=np.int32)
    for i,w in enumerate(words):
        validate(w,18)
        tokens[i,:len(w)] = w
    picked = np.full((len(words),len(keys)),-1,dtype=np.int16)
    flag = np.zeros_like(picked,dtype=np.int8)
    for t in tokens.T:
        key = (t//2)[:,None]
        first = (picked<0)&(((1<<key)&keys)>0)
        flag = np.where(first|(patch&(picked==key)),(t%2).astype(np.int8)[:,None],flag)
        picked = np.where(first,key,picked)
    return flag


@lru_cache(1)
def native():
    p = Path(__file__).resolve().parents[1]/'work'/'.cache'/'resolver'/'count.so'
    f = ct.CDLL(str(p)).resolver
    f.argtypes = [ct.c_int]+[ct.c_void_p]*6
    f.restype = ct.c_int
    return f


def posterior(observed,labels):
    n = len(labels)
    require(1<=n<=32 and observed.shape==(n,241),'posterior')
    hit = (observed==np.array(labels)[:,None])
    bits = np.ascontiguousarray((1<<np.arange(n,dtype=np.uint32))@hit.astype(np.uint32))
    pair = np.empty((241,241),dtype=float)
    mode = np.empty(4)
    best = np.empty(3,dtype=np.int32)
    work = np.zeros(5,dtype=np.int64)
    score = np.empty(3)
    ret = native()(n,*(a.ctypes.data for a in (bits,pair,mode,best,work,score)))
    require(ret==0 and abs(pair.sum()-1)<1.e-10 and abs(mode.sum()-1)<1.e-10,'unsupported tape')
    info = dict(mass=mode.tolist(),positive=work[:4].tolist(),triples=int(work[4]),
                best=best.tolist(),evidence=float(score[0]),peak=float(score[1]),
                numer=float(score[2]),signature=digest(pair.tobytes()))
    return pair.sum(axis=1),pair,info


def gram_value(a,b,j,same,lengths=range(12,19),width=10):
    # a,b are sizes and j the intersection size.
    u = a+b-j
    if u==0:
        return 0.
    d = 1-u/width
    s = 0.
    for n in lengths:
        hits = 1-(1-a/width)**n-(1-b/width)**n+d**n
        common = j/u*(1-d**n) if same else sum(
            j/width*d**i*(1-1/width)**(n-1-i) for i in range(n))
        s += (hits+common)/4
    return s/len(lengths)


@lru_cache(1)
def gram():
    tab = np.zeros((2,11,11,11))
    for a in range(11):
        for b in range(11):
            for j in range(max(0,a+b-10),min(a,b)+1):
                for k in range(2):
                    tab[k,a,b,j] = gram_value(a,b,j,k==0)
    u = np.arange(1024)
    size = np.array([int(i).bit_count() for i in u])
    shape = size[:,None],size[None,:],size[u[:,None]&u]
    x,y = tab[(0,)+shape],tab[(1,)+shape]
    g = np.block([[x,y],[y,x]])
    g.setflags(write=False)
    return g
