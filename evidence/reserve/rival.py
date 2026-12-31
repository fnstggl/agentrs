"""Single-thread conventional reserve buyer and solver."""
import ctypes as C
import json
import os
from functools import lru_cache


@lru_cache(None)
def native():
    lib=C.CDLL(os.environ.get('RESERVE_RIVAL','work/.cache/reserve_rival.so'))
    f=lib.rival
    f.argtypes=[C.c_int,C.POINTER(C.c_int),C.POINTER(C.c_int)]+[C.c_int]*4+[C.c_void_p,C.c_int]
    f.restype=C.c_int
    return f


def _call(x,y,buyer,params):
    n=len(x)
    if not 2<=n<=32 or n!=len(y):
        raise ValueError('purchase count')
    def rows(tape):
        if any(len(t)!=14 for t in tape):
            raise ValueError('word length')
        return (C.c_int*(n*14))(*(int(v) for t in tape for v in t))
    memory=C.create_string_buffer(65536)
    status=native()(n,rows(x),rows(y),int(buyer),*params,memory,len(memory))
    if status:
        raise ValueError((status,memory.value.decode()))
    return json.loads(memory.value)


def solve(x,y):
    answer=_call(x,y,False,(20,64,5))
    return dict(answer.pop('chosen'),work=answer)


def buy(x,y):
    answer=_call(x,y,True,(9,44,2))
    return answer.pop('word'),answer
