"""Nonprivileged conditional draws and eight public behavioral disagreements."""
import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from lab.graph import check
from work.route import digest
from .review.solver import FIELDS


@lru_cache(1)
def library():
    lib = ct.CDLL(os.environ['RECEIVER_MASS_LIB'])
    p,i = ct.c_void_p,ct.c_int
    lib.receiver_draw.argtypes = [i,i,p,i,ct.c_uint64,p,p,p]
    lib.receiver_small_forecast.argtypes = [i,p,i,p,p]
    for fn in (lib.receiver_draw,lib.receiver_small_forecast):
        fn.restype = i
    return lib


def fingerprint(arr):
    return digest(arr.astype('<i4').tobytes())


def draw(terms,data,n,seed):
    check(terms in (2,3) and 1<=n<=8192 and len(data)<=30)
    check(all(0<=c<8448 and y in (0,1) for c,y in data))
    x = np.array(data,dtype=np.int32,order='C').reshape(-1,2)
    models = np.zeros((n,3),dtype=np.int32)
    totals = np.zeros((n,8),dtype=np.int32)
    bill = (ct.c_uint64*len(FIELDS))()
    err = library().receiver_draw(terms,len(x),x.ctypes.data,n,seed,bill,
                                  models.ctypes.data,totals.ctypes.data)
    check(err==0 and (totals>=0).all() and (totals<=256*n).all())
    stats = dict(zip(FIELDS,bill))
    stats.update(fork_evaluations=512*n,context_bits=256*8*n,random_contexts=256)
    return models,totals,stats


def predict_small(models,codes):
    check(models.shape[1]==3 and models.dtype==np.int32 and models.flags.c_contiguous)
    check(all(type(c) is int and 0<=c<8448 for c in codes))
    q = np.array(codes,dtype=np.int32)
    result = np.zeros((len(models),len(codes)),dtype=np.uint8)
    err = library().receiver_small_forecast(len(codes),q.ctypes.data,len(models),
                                            models.ctypes.data,result.ctypes.data)
    check(err==0)
    return result
