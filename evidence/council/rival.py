"""Independent cold search and acquisition for 24-way latent priorities."""
import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path


@lru_cache(maxsize=1)
def _entry():
    default=Path(__file__).resolve().parents[1]/'work'/'.cache'/'council_rival.so'
    fn=ct.CDLL(os.environ.get('COUNCIL_RIVAL_LIB',str(default))).council_rival
    fn.argtypes=[ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.c_int,ct.c_void_p,ct.c_int]
    fn.restype=ct.c_int
    return fn


def _array(rows,length,bound):
    if type(rows) is not list or not 2<=len(rows)<=32:
        raise ValueError('prefix')
    for row in rows:
        if type(row) is not list or len(row)!=length or any(
                type(v) is not int or v<0 or v>=bound for v in row):
            raise ValueError('record')
    return (ct.c_int*(len(rows)*length))(*(v for w in rows for v in w))


def _report(x,y,flag):
    xx,yy=_array(x,9,25),_array(y,8,2)
    if len(x)!=len(y) or (flag==0 and len(x)>=32):
        raise ValueError('prefix')
    out=ct.create_string_buffer(16384)
    err=_entry()(len(x),xx,yy,flag,out,len(out))
    if err:
        raise ArithmeticError(('council solver',err))
    return json.loads(out.value)


def solve_report(x,y):
    report=_report(x,y,1)
    return tuple(report['project']),report


def map_report(x,y):
    report=_report(x,y,2)
    return tuple(report['map']),report


def buy_report(x,y):
    report=_report(x,y,0)
    return report['word'].copy(),report


def solve(x,y):
    return solve_report(x,y)[0]


def buy(x,y):
    return buy_report(x,y)[0]


def setup():
    _entry()
    return dict(static_tables=0)
