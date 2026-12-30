"""Shared unsigned relationship, independent signs. Return ordinal queries only."""
import numpy as np
from .experience import create,decisions,BATCH,FUTURE


def make(rng,n,balanced,length):
    data=rng.integers(256,size=(BATCH,n,2,length),dtype=np.uint8)
    if balanced:
        data[:,0,1]=data[:,0,0]
        bits=np.unpackbits(data[:,1:balanced+1,0],axis=-1)
        data[:,1:balanced+1,1]=np.packbits(rng.permuted(bits,axis=-1),axis=-1)
    return data


def batch(h,i):
    rng=np.random.default_rng([678013,h,i])
    donors=[create(rng) for _ in range(BATCH)]
    related=[([[a,b,d,int(rng.choice([-1,1]))] for a,b,d,_ in z],1) for z,f in donors]
    first=make(rng,16,11,5)
    second=make(rng,8,7,5)
    later=make(rng,FUTURE,0,10)
    return (first,decisions(first,donors),second,decisions(second,related),
           later,decisions(later,related))
