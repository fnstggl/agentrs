"""Conventional bounded discrete inference from paid intensity reports."""
from functools import lru_cache
import ctypes as c
import os
import numpy as np


@lru_cache(1)
def native():
    f = c.CDLL(os.environ.get('INTENSITY_RIVAL_LIB','work/.cache/intensity/rival.so')).intensity_fit
    f.argtypes = [c.c_int]+[c.c_void_p]*5
    f.restype = c.c_int
    return f


def solve_log(x,y):
    a,b = np.asarray(x),np.asarray(y)
    if (a.shape not in ((16,8),(32,8)) or a.shape!=b.shape or a.dtype.kind not in 'iu' or
        b.dtype.kind not in 'iuf' or not np.isfinite(b).all() or a.min()<0 or a.max()>4096 or
        a[0].any() or a[1,:7].any() or a[1,7]!=4096):
        raise ValueError('input')
    a,b = np.ascontiguousarray(a,'i4'),np.ascontiguousarray(b,'f8')
    output,summary,counts = np.zeros((2,2,14),'i4'),np.zeros(4),np.zeros(16,'u8')
    status = native()(a.size,*(v.ctypes.data for v in (a,b,output,summary,counts)))
    if status:
        raise ValueError('native status',status)
    chosen,peak = [[[m,l,w] for m,l,*w in arm] for arm in output.tolist()]
    work = dict(zip('restarts sweeps sites unchanged proposals projections profiles samples judged panel degenerate polish families sampling_sweeps static_control isolated'.split(),
                    counts.tolist(),strict=True))
    work.update(zip('sign peak_loss keep_loss chosen_loss'.split(),summary.tolist(),strict=True))
    return chosen,dict(work,peak=peak)


def solve(x,y):
    return solve_log(x,y)[0]


def solve_both(x,y):
    distilled,log = solve_log(x,y)
    peak = log.pop('peak')
    return dict(peak=peak,distilled=distilled,work=log)
