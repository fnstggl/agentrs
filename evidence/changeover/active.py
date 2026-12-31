"""Ordered legal probes and a conventional three-setting estimator."""
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
import math
import os

LIMIT=180000
STATS=('children','impossible','duplicate_choices','updates','trimmed','score_pruned',
       'prefix_columns','entropy_scores','draws','design_predictions','proposed','menu_omitted',
       'head_fits','choices','planning_questions','selection_predictions','mutations',
       'cartesian','completion_draws','rate_draws','rate_clips','width','observations','immediate_bank','confirm_bank')
LAWS=('Original','Rebind','Immediate','Confirm')


@lru_cache(maxsize=1)
def lib():
    v=ct.CDLL(os.environ['CHANGEOVER_ACTIVE_LIB'])
    p,i=ct.c_void_p,ct.c_int
    v.coa_create.argtypes=[i]
    v.coa_create.restype=p
    v.coa_close.argtypes=[p]
    v.coa_close.restype=None
    v.coa_stats.argtypes=[p,p]
    v.coa_stats.restype=None
    v.coa_ask.argtypes=[p,p,p]
    v.coa_append.argtypes=[p,p,i,ct.c_double]
    v.coa_choose.argtypes=[p,p,p]
    return v


@contextmanager
def engine():
    v=lib()
    handle=v.coa_create(LIMIT)
    if not handle:
        raise RuntimeError('initialization failed')
    try:
        yield handle
    finally:
        v.coa_close(handle)


def stats(h):
    values=(ct.c_int64*len(STATS))()
    lib().coa_stats(h,values)
    return dict(zip(STATS,values,strict=True),cap=LIMIT,complete=False)


def append(h,word,value):
    if (type(word) is not list or len(word)>8 or
        any(type(v) is not int or not 0<=v<10 for v in word) or
        isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)):
        raise ValueError('word or price')
    data=(ct.c_int*8)(*word)
    if lib().coa_append(h,data,len(word),float(value)):
        raise ValueError('ordered alphabet expected')


def probe(ask):
    x,y,events=[],[],[]
    with engine() as h:
        for i in range(32):
            if i<2:
                word=[] if not i else [0,0]
                info=dict(opening=True)
            else:
                data=(ct.c_int*8)()
                score=(ct.c_double*6)()
                length=lib().coa_ask(h,data,score)
                if length<1:
                    raise RuntimeError('no legal offer')
                word=data[:length]
                info=dict(entropy=score[0],menu=int(score[1]),masses=score[2:])
            info['before']=stats(h)
            events.append(info)
            answer=float(ask(word.copy()))
            x.append(word)
            y.append(answer)
            append(h,word,answer)
        return dict(x=x,y=y,events=events,work=stats(h))


def fit(x,y):
    if len(x)!=len(y) or len(x) not in (16,32) or x[:2]!=[[],[0,0]]:
        raise ValueError('expected 16 or 32 active observations')
    with engine() as h:
        for word,value in zip(x,y,strict=True):
            append(h,word,value)
        output=(ct.c_int*30)()
        score=(ct.c_double*6)()
        kind=lib().coa_choose(h,output,score)
        if kind<0:
            raise RuntimeError('fit failed')
        name='Recode' if kind==0 and y[0]<0 else LAWS[kind]
        rows=output[:10] if kind<2 else [output[j:j+10] for j in (0,10,20)]
        return (name,rows),dict(stats(h),masses=score[2:],hits=int(score[0]),total=int(score[1]))
