"""Paid clone transcripts. The truth stays on the host side."""
from functools import lru_cache
from itertools import product
from random import Random
import numpy as np
from .host import reading,anchors
from lab.path_memory import design,STATIC


@lru_cache(None)
def bank():
    rng=Random(762501)
    lib=anchors()
    for j in range(4094):
        w=[[rng.randrange(25),rng.randrange(1,4)] for _ in range(6)]
        length=(1,2,3,6)[j%4]
        lib.append([[0,1]]*(6-length)+w[-length:])
    for j in range(2048):
        lib.append([[rng.randrange(25),rng.randrange(1,4)] for _ in range(10+4*(j%2))])
    return lib


@lru_cache(None)
def matrix():
    words=bank()
    out=np.empty((len(words),STATIC),dtype='f')
    for first in range(0,len(words),128):
        value=design(words[first:first+128])
        out[first:first+len(value)]=value[:,:STATIC]
    return out


@lru_cache(None)
def simple(snap):
    return [(c,a,b) for c,a,b in product(range(6,19) if snap else [0],
             range(1,7 if snap else 11),range(1,7 if snap else 11)) if a==b or min(a,b)==1]


def paid(group,index):
    rng=Random(194002110+20000*group+index)
    terms=rng.sample(simple(bool(rng.getrandbits(1))),rng.randint(2,5))
    device=[(c,a,b,rng.randint(1,8)) for c,a,b in terms],int(rng.getrandbits(1))
    positions=[0,1]+rng.sample(range(2,4096),30)+rng.sample(range(4096,6144),32)
    words=bank()
    observations=[reading(device,words[i]) for i in positions]
    fee=sum(2+2*len(words[i]) for i in positions)
    return positions,observations,fee


def panel(group,start,n):
    ids,reply,fees=zip(*(paid(group,j) for j in range(start,start+n)))
    return np.array(ids,dtype=np.int16),np.array(reply,dtype=np.int16),sum(fees)
