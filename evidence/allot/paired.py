"""Apply the structured posterior to the independent fixed block design.

A pair can be repeated across a block boundary. Split at the schedule's
known (1,2,3) boundaries even then, leaving the two codes identical.
No changed query or additional observation. No use for unstructured lists.
"""
import ctypes as ct
from . import challenge as c


def blocks(item):
    if item in c.OPEN:
        return c.decode(item)
    req,slots = item
    if len(req)!=6 or len(slots)!=6 or min(len(set(req)),len(set(slots)))!=1:
        raise ValueError('expected blocks')
    codes = [(255^i)|(j<<8) for i,j in zip(req,slots,strict=True)]
    a,b,d = codes[0],codes[1],codes[3]
    if codes!=[a,b,b,d,d,d]:
        raise ValueError('run length')
    return [3,int(len(set(slots))==1),a,b,d,1,2,3]


def fit(x,y):
    if len(x)!=len(y) or len(x) not in (16,32) or x[:2]!=c.OPEN:
        raise ValueError('prefix')
    with c.begin(False) as h:
        for item,price in zip(x,y,strict=True):
            encoded = (ct.c_int*8)(*blocks(item))
            if c.native().ac_add(h,encoded,price):
                raise RuntimeError('conditioning')
        w,stats = (ct.c_int*16)(),(ct.c_double*6)()
        i = c.native().ac_select(h,w,stats)
        if i<0:
            raise RuntimeError('selection')
        label = 'Reverse' if i==0 and y[0]<0 else c.MODE[i]
        return (label,[w[:8],w[8:]]),dict(c.work(h),masses=stats[2:],hits=int(stats[0]),
                                             total=int(stats[1]))
