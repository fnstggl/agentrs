"""Service-only build of the same competitor allowing two intermediate n values."""
import subprocess
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from . import port
from .review import alt
from .records import ROOT,CACHE,require
from .compile import emit


@lru_cache
def function():
    f=CDLL(str(CACHE/'service_alt.so')).alt
    f.argtypes=[c_int]+[c_void_p]*4
    f.restype=c_int
    return f


def other(x,y):
    port.check(x,y)
    require(len(x) in (16,20,24,32),'service')
    a=np.ascontiguousarray(x,dtype='i4')
    b=np.ascontiguousarray(y,dtype='f8')
    out=np.zeros((3,86),np.int32)
    info=np.zeros(16)
    require(function()(len(x),a.ctypes.data,b.ctypes.data,out.ctypes.data,info.ctypes.data)==1,'alt')
    return emit(alt.unpack(out[0])),info.tolist()


if __name__=='__main__':
    raw=(ROOT/'review'/'alt.cpp').read_text()
    guard='if(n!=16&&n!=32)return 0;'
    require(raw.count(guard)==1,'guard')
    src=raw.replace(guard,'if(n!=16&&n!=20&&n!=24&&n!=32)return 0;')
    CACHE.mkdir(parents=True,exist_ok=True)
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off',
                    '-shared','-fPIC','-x','c++','-','-o',str(CACHE/'service_alt.so')],
                   input=src.encode(),check=True)
