"""Cold projected, best-explored graph and eight-frame feedback baselines."""
import ctypes as ct
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(1)
def _load():
    fallback=Path(__file__).resolve().parents[1]/'work'/'.cache'/'telem_rival.so'
    api=ct.CDLL(os.environ.get('TELEM_RIVAL_LIB',str(fallback)))
    api.telem_rival.argtypes=[ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.c_int,
                              ct.c_void_p,ct.c_int]
    api.telem_rival.restype=ct.c_int
    api.telem_init.argtypes=[]
    api.telem_init.restype=ct.c_int
    return api


def setup():
    """Shared immutable 16-bit change mask to active-pair incidence."""
    if _load().telem_init()!=3:
        raise ArithmeticError('pair enumeration')
    return dict(entries=65536,bytes=65536*16,pair_tests=120*65536)


def _copy(rows,upper):
    if type(rows)!=list or not 2<=len(rows)<=32:
        raise ValueError('history')
    for w in rows:
        if type(w)!=list or len(w)!=8 or any(type(t)!=int or not 0<=t<upper for t in w):
            raise ValueError('record')
    return (ct.c_int*(8*len(rows)))(*(t for w in rows for t in w))


def _call(x,y,arm):
    data,answers=_copy(x,65536),_copy(y,2)
    if len(x)!=len(y) or (arm==0 and len(x)>=32):
        raise ValueError('cap')
    dest=ct.create_string_buffer(16384)
    result=_load().telem_rival(len(x),data,answers,arm,dest,len(dest))
    if result!=0:
        raise ArithmeticError(('rival kernel',result))
    return json.loads(dest.value)


def buy_report(x,y):
    work=_call(x,y,0)
    return work['word'].copy(),work


def solve_report(x,y):
    work=_call(x,y,1)
    return tuple(work['project']),work


def map_report(x,y):
    work=_call(x,y,2)
    return tuple(work['map']),work


def buy(x,y):
    return buy_report(x,y)[0]


def solve(x,y):
    return solve_report(x,y)[0]


def map_solve(x,y):
    return map_report(x,y)[0]
