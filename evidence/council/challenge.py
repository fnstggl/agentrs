"""Cold posterior rejuvenation and direct optimization of sequence predictions."""
import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path


@lru_cache(maxsize=1)
def _entry():
    default = Path(__file__).resolve().parents[1]/'work'/'.cache'/'council_challenge.so'
    fn = ct.CDLL(os.environ.get('COUNCIL_CHALLENGE_LIB', str(default))).council_challenge
    fn.argtypes = [ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.c_void_p, ct.c_int]
    fn.restype = ct.c_int
    return fn


def setup():
    _entry()
    return dict(static_tables=0)


def _array(a, width, bound):
    if type(a) is not list or not 2 <= len(a) <= 32:
        raise ValueError('prefix')
    for row in a:
        if type(row) is not list or len(row) != width or any(
                type(v) is not int or not 0 <= v < bound for v in row):
            raise ValueError('record')
    return (ct.c_int * (len(a)*width))(*(v for row in a for v in row))


def solve(x, y):
    xx, yy = _array(x, 9, 25), _array(y, 8, 2)
    if len(x) != len(y):
        raise ValueError('length')
    out = ct.create_string_buffer(16384)
    code = _entry()(len(x), xx, yy, out, len(out))
    if code:
        raise ArithmeticError(('council challenge', code))
    report = json.loads(out.value)
    appeal, ranks = report['selected']
    return dict(appeal=appeal, ranks=ranks, work=report['work'])
