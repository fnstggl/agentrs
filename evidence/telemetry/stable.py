"""Fresh pooled solver with independently reconstituted shorter-prefix starts."""
import ctypes as ct
import json
import os
from functools import lru_cache
from pathlib import Path

if __package__:
    from . import rival
else:
    import rival


@lru_cache(1)
def _native():
    fallback=Path(__file__).resolve().parents[1]/'work'/'.cache'/'telem_stable.so'
    obj=ct.CDLL(os.environ.get('TELEM_STABLE_LIB',str(fallback)))
    obj.telem_init.argtypes=[]
    obj.telem_init.restype=ct.c_int
    if obj.telem_init()!=3:
        raise ArithmeticError('pair enumeration')
    entry=obj.telem_stable
    entry.argtypes=[ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.c_int,ct.c_void_p,ct.c_int]
    entry.restype=ct.c_int
    return entry


def solve_report(x,y,project=True):
    a,b=rival._copy(x,65536),rival._copy(y,2)
    if len(x)!=len(y) or type(project)!=bool:
        raise ValueError('history')
    dest=ct.create_string_buffer(16384)
    result=_native()(len(x),a,b,int(project),dest,len(dest))
    if result:raise ArithmeticError(('prefix recovery',result))
    work=json.loads(dest.value)
    return tuple(work['project' if project else 'map']),work


def solve(x,y):
    return solve_report(x,y)[0]


def map_report(x,y):
    return solve_report(x,y,False)


def setup():
    _native()
    return dict(entries=65536,bytes=65536*16,pair_tests=120*65536)
