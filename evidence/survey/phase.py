"""Additional sign-moment estimator, on the frozen tapes only."""
from pathlib import Path
import ctypes as ct
from functools import lru_cache
if __package__:
    from .rival import NAMES
else:
    from rival import NAMES

LIB=Path('work/.cache/survey/phase.so')
FIELDS=NAMES+('integration_orders branch_calculations omitted_branches truncations '
              'covariance_updates scaled_tails variance_guards prunings max_local_omission '
              'min_z width candidate_phases mass_sum').split()


@lru_cache(1)
def native():
    f=ct.CDLL(str(LIB.resolve())).survey_phase
    z=ct.POINTER(ct.c_int)
    f.argtypes=[ct.c_int,z,z,z,ct.POINTER(ct.c_double)]
    f.restype=ct.c_int
    return f


def solve(x,y):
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
    bill=(ct.c_double*48)()
    if native()(n,a,b,out,bill):
        raise ValueError('inconsistent or unsupported paid prefix')
    work={k:v if j in (25,27,28,29,30,41,42,45) else int(v) for j,(k,v) in enumerate(zip(FIELDS,bill))}
    spec={'kind':('flat','key','lag','run')[out[0]]}
    if out[0]==1:
        spec['direction']=out[1]
    elif out[0]>1:
        spec['field']=out[2:]
    return spec,work
