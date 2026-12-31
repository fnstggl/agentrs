"""Joint parameter relaxation, discrete reconstruction and posterior consensus."""
from functools import lru_cache
import ctypes as c
import os
import numpy as np


@lru_cache(1)
def native():
    f = c.CDLL(os.environ.get('INTENSITY_REFINE_LIB','work/.cache/intensity/refine.so')).intensity_refit
    f.argtypes = [c.c_int]+[c.c_void_p]*5
    f.restype = c.c_int
    return f


def solve_both(x,y):
    a,b = np.asarray(x),np.asarray(y)
    if (a.shape not in ((16,8),(32,8)) or a.shape!=b.shape or a.dtype.kind not in 'iu' or
        b.dtype.kind not in 'iuf' or not np.isfinite(b).all() or a.min()<0 or a.max()>4096 or
        a[0].any() or a[1,:7].any() or a[1,7]!=4096):
        raise ValueError('input')
    a,b = np.ascontiguousarray(a,'i4'),np.ascontiguousarray(b,'f8')
    output,summary,counts = np.zeros((2,2,14),'i4'),np.zeros(9),np.zeros(23,'u8')
    status = native()(a.size,*(v.ctypes.data for v in (a,b,output,summary,counts)))
    if status:
        raise ValueError('native status',status)
    peak,distilled = [[[m,l,w] for m,l,*w in arm] for arm in output.tolist()]
    keys = ('restarts sweeps sites unchanged proposals profiles families static_control isolated '
            'relaxations steps accepted rays paired neighborhoods single joint '
            'integrals draws inside targets judged edited')
    work = dict(zip(keys.split(),counts.tolist(),strict=True))
    loss = 'sign keep_loss original_loss single_loss joint_loss quantized_loss peak_loss chosen_loss effective'
    work.update(zip(loss.split(),summary.tolist(),strict=True))
    return dict(peak=peak,distilled=distilled,work=work)


def solve(x,y):
    return solve_both(x,y)['distilled']
