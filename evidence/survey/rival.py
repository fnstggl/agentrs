"""Conditional geometry and comparison projection, native fixed-work implementation."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache

LIB = Path('work/.cache/survey/rival.so')
NAMES=('orders flat_possible key_options lag_possible run_possible lag_visited lag_components '
       'run_visited run_components chains flights reflections hit_cap resets samples gaussian_innovations '
       'smc_entries smc_resamples smc_draws orientations edges starts flips design expansions score '
       'paid_wrong lag_log_weight run_log_weight objective modal_share regularized fallback').split()


@lru_cache(1)
def native():
    fn=ct.CDLL(str(LIB.resolve())).survey_rival
    z=ct.POINTER(ct.c_int)
    fn.argtypes=(ct.c_int,z,z,ct.c_int,z,ct.POINTER(ct.c_double))
    fn.restype=ct.c_int
    return fn


def _use(x,y,action):
    n=len(x)
    if (len(y)!=n or not 2<=n<=32 or x[:2]!=[[0]+[4]*12,[300]+[4]*12]
            or any(len(w)!=13 or type(w[0]) is not int or not 0<=w[0]<576 or
                   any(type(i) is not int or i not in range(4) for i in w[1:]) for w in x[2:])
            or any(len(w)!=12 or any(type(i) is not int or i not in (-2,-1,1,2) for i in w) for w in y)
            or any(i*y[0][0]<=0 for w in y for i in w)
            or y[:2]!=[[y[0][0]]*12]*2 or abs(y[0][0])!=1):
        raise ValueError('invalid paid inputs')
    a=(ct.c_int*(13*n))(*(i for w in x for i in w))
    b=(ct.c_int*(12*n))(*(i for w in y for i in w))
    out=(ct.c_int*578)()
    stats=(ct.c_double*40)()
    status=native()(n,a,b,int(action),out,stats)
    if status:
        raise ValueError('inconsistent or unsupported paid prefix')
    detail={k:v if j in (25,27,28,29,30) else int(v) for j,(k,v) in enumerate(zip(NAMES,stats))}
    if action:
        return out[:13],detail
    s=dict(kind=('flat','key','lag','run')[out[0]])
    if out[0]==1:
        s['direction']=out[1]
    elif out[0]>1:
        s['field']=out[2:]
    return s,detail


def buy(x,y):
    return _use(x,y,True)


def solve(x,y):
    return _use(x,y,False)
