"""Active binary comparison tallies. The fitter accepts this buyer's words."""
from contextlib import contextmanager
from functools import lru_cache
from itertools import groupby
import ctypes as ct
import math
import os

WORK=('likelihoods','resampled','parents','lines','proposals','ambiguous_rejects',
      'moves','offered','skipped','entropy','design_predictions','draws','candidates',
      'duplicates','head_fits','planned','truths','edits','valid_edits','observations',
      'particles_per_law','steps_per_particle')
MODE=('Aligned','Binding','Queue','Flexible')
OPEN=[[[],[]],[[0],[0]]]


@lru_cache(maxsize=1)
def native():
    v=ct.CDLL(os.environ['ALLOT_CHALLENGE_LIB'])
    ptr=ct.c_void_p
    v.ac_new.argtypes=[ct.c_int]
    v.ac_new.restype=ptr
    v.ac_delete.argtypes=[ptr]
    v.ac_delete.restype=None
    v.ac_add.argtypes=[ptr,ptr,ct.c_double]
    v.ac_propose.argtypes=[ptr,ptr,ptr]
    v.ac_select.argtypes=[ptr,ptr,ptr]
    v.ac_stats.argtypes=[ptr,ptr]
    v.ac_stats.restype=None
    return v


@contextmanager
def begin(planning):
    handle=native().ac_new(int(planning))
    if not handle:
        raise RuntimeError('posterior setup')
    try:
        yield handle
    finally:
        native().ac_delete(handle)


def work(h):
    data=(ct.c_int64*len(WORK))()
    native().ac_stats(h,data)
    return dict(zip(WORK,data,strict=True),complete=False)


def decode(word):
    if (type(word) is not list or len(word)!=2 or
        any(type(side) is not list or len(side)>6 or
            any(type(v) is not int or not 0<=v<256 for v in side) for side in word)):
        raise ValueError('allotment word')
    req,slots=word
    if word==OPEN[0]:
        return [0]*8
    if word==OPEN[1]:
        return [1,0,255,0,0,1,0,0]
    if len(req)!=6 or len(slots)!=6 or (len(set(req))!=1 and len(set(slots))!=1):
        raise ValueError('expected a repeated side')
    column=len(set(slots))==1
    parsed=[(255^i|(j<<8),sum(1 for t in entries)) for (i,j),entries in groupby(zip(req,slots))]
    pair,mult=zip(*parsed)
    if sorted(mult)!=[1,2,3] or len(set(pair))!=3:
        raise ValueError('expected three distinct comparisons')
    return [3,int(column),*pair,*mult]


def read(h,word,value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('finite price')
    if native().ac_add(h,(ct.c_int*8)(*decode(word)),float(value)):
        raise RuntimeError('conditioning failed')


def propose(h):
    data=(ct.c_int*8)()
    scores=(ct.c_double*6)()
    if native().ac_propose(h,data,scores):
        raise RuntimeError('no online offer')
    requests,slots=[],[]
    for code,length in zip(data[2:5],data[5:8],strict=True):
        requests+=[255^(code&255)]*length
        slots+=[code>>8]*length
    word=[requests,slots]
    if decode(word)!=data[:]:
        raise RuntimeError('inconsistent offer')
    return word,dict(score=scores[0],unique=int(scores[1]),masses=scores[2:])


def probe(ask):
    x,y,events=[],[],[]
    with begin(True) as h:
        for j in range(32):
            if j<2:
                word,event=[side[:] for side in OPEN[j]],dict(opening=True)
            else:
                word,event=propose(h)
            event['before']=work(h)
            events.append(event)
            answer=float(ask([side[:] for side in word]))
            read(h,word,answer)
            x.append(word)
            y.append(answer)
        return dict(x=x,y=y,events=events,work=work(h))


def fit(x,y):
    if len(x) not in (16,32) or len(y)!=len(x) or x[:2]!=OPEN:
        raise ValueError('expected a 16/32 prefix with commissioning readings')
    with begin(False) as h:
        for word,value in zip(x,y,strict=True):
            read(h,word,value)
        w=(ct.c_int*16)()
        stats=(ct.c_double*6)()
        law=native().ac_select(h,w,stats)
        if law<0:
            raise RuntimeError('decision')
        name='Reverse' if law==0 and y[0]<0 else MODE[law]
        return (name,[w[:8],w[8:]]),dict(work(h),masses=stats[2:],hits=int(stats[0]),total=int(stats[1]))
