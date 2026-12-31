"""Project the Phase conditional ensemble into a signed-site comparison program."""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path

if __package__:
    from .phase import FIELDS
else:
    from phase import FIELDS

LIB=Path('work/.cache/survey/phase_relation.so')
FIXED=[round(1800/math.pi*math.asin(math.exp(-d/9))) for d in (1,2,4,9,16,36,288)]
PROJECTION=('known geometry_terms sample_products constant_q unrestricted_q phase_q prior_q projected_q '
            'starts sweeps sites site_values neighbor_visits site_edits threshold_cycles '
            'threshold_edges threshold_values threshold_edits sweep_limits scored_starts '
            'changes_vs_prior changes_vs_phase').split()


@lru_cache(1)
def native():
    f=ct.CDLL(str(LIB.resolve())).survey_phase_relation
    z=ct.POINTER(ct.c_int)
    f.argtypes=[ct.c_int,z,z,z,z,ct.POINTER(ct.c_double)]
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
    out=(ct.c_int*(578+2*576+7))()
    bill=(ct.c_double*70)()
    fixed=(ct.c_int*7)(*FIXED)
    if native()(n,a,b,fixed,out,bill):
        raise ValueError('inconsistent or unsupported paid prefix')
    phase={k:v if j in (25,27,28,29,30,41,42,45) else int(v) for j,(k,v) in enumerate(zip(FIELDS,bill))}
    projection={k:v if 3<=j<=7 else int(v) for j,(k,v) in enumerate(zip(PROJECTION,bill[48:]))}
    work={'phase':phase,'projection':projection}
    spec={'kind':('flat','key','lag','run')[out[0]]}
    if out[0]==1:
        spec['direction']=out[1]
    if out[0]<=1:
        return {m:spec.copy() for m in ('phase','prior','projected')},work
    spec['field']=out[2:578]
    code=[1,1,1,1] if out[0]==2 else [0,1,1,0]
    prior=dict(code=code.copy(),values=out[578:1154],tau=FIXED.copy())
    projected=dict(code=code,values=out[1154:1730],tau=out[1730:1737])
    return dict(phase=spec,prior=prior,projected=projected),work
