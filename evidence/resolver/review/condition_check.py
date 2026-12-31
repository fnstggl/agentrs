"""Alternative route sums for the three-version source."""
from functools import lru_cache
import ctypes as ct
import os
import numpy as np
from aliases.review.reference import check


@lru_cache(1)
def solver():
    fn=ct.CDLL(os.environ['VERIFY_THREE_LIB']).verify_three
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
    fn.restype=ct.c_int
    return fn


def moments(prediction,labels,rules=12):
    n=len(labels)
    q=prediction.shape[1]//rules
    check(prediction.shape==(n,rules*q) and 1<=n<=32 and 1<=q<=120,'shape')
    invalid=(prediction!=np.array(labels)[:,None])
    packed=np.zeros(rules*q,dtype=np.uint32)
    for row in reversed(invalid):
        packed<<=1
        packed|=row
    out=np.empty((rules,2,q),np.float64)
    check(solver()(n,rules,q,packed.ctypes.data,out.ctypes.data)==0,'three-version sums')
    return out
