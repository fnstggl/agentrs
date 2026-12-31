"""Conventional multi-temperature fit for mixed six-command experiments."""
import ctypes as C
import os
from functools import lru_cache
import numpy as np


@lru_cache
def native():
    lib=C.CDLL(os.environ.get('AFTERGLOW_ALT_LIB','work/.cache/afterglow/alt.so'))
    solve=lib.alt
    solve.argtypes=[C.c_int]+[C.c_void_p]*4
    solve.restype=C.c_int
    return solve


def unpack(a):
    m=int(a[0])
    rows=a[1:81].reshape(8,10).tolist() if m>1 else [a[1:6].tolist()]
    taps=a[81:].tolist() if m==3 else []
    assert m in (1,2,3)
    assert all(sorted(r[:5])==list(range(5)) and all(v in (1,2,3) for v in r[5:]) for r in rows)
    assert all(0<=v<5 and v!=j for j,v in enumerate(taps))
    if m==1 and rows[0]==list(range(5)):
        return [0,[],[]]
    return [m,rows,taps]


def solve(x,y):
    a,b=np.asarray(x),np.ascontiguousarray(y,dtype='f8')
    if a.shape not in ((16,6),(32,6)) or b.shape!=a.shape or a.dtype.kind not in 'iu':
        raise ValueError('paid orders')
    if a.min()<0 or a.max()>=8192 or not np.isfinite(b).all():
        raise ValueError('invalid commands or measurements')
    if a[:2].tolist()!=[[31]*6,[31]*5+[1023]]:
        raise ValueError('opening')
    a=np.ascontiguousarray(a,dtype='i4')
    result=np.zeros((3,86),np.int32)
    work=np.zeros(16,np.float64)
    if native()(len(a),a.ctypes.data,b.ctypes.data,result.ctypes.data,work.ctypes.data)!=1:
        raise RuntimeError('invalid bank')
    keys='evaluations orders accepted resampled exchanges attempts projected context_ticks'.split()
    d=dict(zip(keys,map(int,work[:8])))
    d['search_evaluations']=d['evaluations']
    d['evaluations']+=d['projected']
    d.update(sign=int(work[9]),static=float(work[8]),fade=float(work[10]),trail=float(work[11]),
             snapshots=int(work[12]),losses=work[13:].tolist(),minimum=unpack(result[1]),
             medoid=unpack(result[2]))
    return unpack(result[0]),d
