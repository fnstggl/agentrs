"""Conventional quartet posterior. Compile adjacent C++17 source before calling."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

LIB = Path('work/.cache/phrases/rival.so')
NAMES = ('quartets prior_states cover_scans draw_scans covers attempted compatible '
         'relaxed_rows rejected distinct_proxy_models proxy_frames repair_moves menu_options '
         'clip_events cpu_stop fixed_optimal fixed_suffix predicates_optimal predicates_suffix '
         'possible_optimal possible_suffix samples_optimal samples_suffix fallbacks isolated paid_miss '
         'pre_residual_mass_optimal pre_residual_mass_suffix').split()


@lru_cache(1)
def _native():
    run=ct.CDLL(str(LIB.resolve())).phrase_rival
    arr=ct.POINTER(ct.c_int)
    run.argtypes=(ct.c_int,arr,arr,ct.c_int,arr,ct.POINTER(ct.c_double))
    run.restype=ct.c_int
    return run


def _call(x,y,buying):
    n=len(x)
    if (not 2<=n<=32 or len(y)!=n or x[:2]!=[[0]*28,[1]+[0]*27]
        or any(len(a)!=28 for group in (x,y) for a in group)
        or any(type(i) is not int or not 0<=i<=24 for a in x for i in a)
        or any(type(i) is not int or not -112<=i<=112 for a in y for i in a)):
        raise ValueError('invalid paid history')
    block=ct.c_int*(n*28)
    values=(ct.c_int*578)()
    stats=(ct.c_double*len(NAMES))()
    status=_native()(n,block(*(i for a in x for i in a)),block(*(i for a in y for i in a)),
                     int(buying),values,stats)
    if status:
        raise RuntimeError('native rival failure '+str(status))
    work={k:(v if k.startswith('pre_residual') else int(v)) for k,v in zip(NAMES,stats)}
    if buying:
        return values[:28],work
    kind=('line','key','optimal','suffix')[values[0]]
    spec={'kind':kind}
    if kind=='key':
        spec['glyph']=values[1]
    elif kind in ('optimal','suffix'):
        spec['matrix']=[values[2+24*i:26+24*i] for i in range(24)]
    return spec,work


def buy(x,y):
    return _call(x,y,True)


def solve(x,y):
    return _call(x,y,False)
