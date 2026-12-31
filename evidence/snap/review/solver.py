"""Collapsed finite geometry posterior, purchase design and one-graph projection."""
import ctypes as ct
import hashlib
import json
import os

import numpy as np


OPEN=[[0]*4,[1,16,17,0]]
BASE=['site_draws','likelihoods','winner_pairs','color_terms','proposals','invalid',
      'accepted','resampled','threshold_ticks']
FIT=BASE+['forecast_ticks','nominees','nominee_ticks','color_fits','gray_masks','starts']


def native():
    lib=ct.CDLL(os.environ.get('SNAP_SOLVER_LIB','work/.cache/snap/solver.so'))
    lib.reconstruct.argtypes=[ct.c_int]+[ct.c_void_p]*5
    lib.reconstruct.restype=None
    return lib


def check(x,y):
    if type(x)is not list or type(y)is not list or len(x)!=len(y)or x[:2]!=OPEN:
        raise ValueError('prefix')
    for seq,high in ((x,256),(y,2)):
        if any(type(v)is not list or len(v)!=4 or any(type(t)is not int or t<0 or t>=high
               for t in v) for v in seq):
            raise ValueError('word or response')


def spec(a):
    threshold,credit,colors,*q=a.tolist()
    return [threshold,credit,[] if threshold else sorted([p,(colors>>k)&1]for k,p in enumerate(q)if p>=0)]


def solve(x,y):
    check(x,y)
    if len(x)not in (16,32):
        raise ValueError('deadline')
    words=np.array(x,dtype='i4')
    bits=np.array(y,dtype='i4')
    counts=np.zeros(len(FIT),'u8')
    result=np.zeros((3,11),'i4')
    estimate=np.zeros(10,'f8')
    native().reconstruct(len(x),*(a.ctypes.data for a in (words,bits,counts,result,estimate)))
    model,peak,medoid=map(spec,result)
    weights=estimate.tolist()
    work=dict(zip(FIT,counts.tolist()))
    work.update(law_mass=weights[:4],relative_log_z=weights[4],minimum_ess_ratio=weights[5],
                peak=peak,medoid=medoid,utility=weights[6:])
    return model,work


def _hash(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def buyer(ask):
    lib=native()
    ptr=ct.c_void_p
    lib.instantiate.argtypes=[ptr]
    lib.instantiate.restype=ptr
    for method in (lib.observe,lib.design):
        method.argtypes=[ptr,ptr,ptr]
        method.restype=None
    lib.dispose.argtypes=[ptr]
    lib.dispose.restype=None
    x,y,events=[],[],[]
    fields=BASE+['forecast_ticks','query_scores','predicted_ticks','butterfly_pairs']
    stats=np.zeros(len(fields),'u8')
    obj=lib.instantiate(stats.ctypes.data)
    try:
        for n in range(32):
            extra={}
            if n<2:
                word=OPEN[n].copy()
                prior=.5 if n==0 else 1./(1.+19.**(4-2*sum(y[0])))
                forecast=[.05+.9*prior]*4
            else:
                a=np.zeros(4,'i4')
                info=np.zeros(12,'f8')
                lib.design(obj,a.ctypes.data,info.ctypes.data)
                word=a.tolist()
                vals=info.tolist()
                forecast=vals[:4]
                extra=dict(empirical=vals[4],benefit=vals[5],information=vals[6],
                           law_mass=vals[7:11],minimum_ess_ratio=vals[11])
            events.append(dict(n=n,before=_hash([x,y,word]),forecast=forecast,
                               counts=stats.tolist(),**extra))
            reply=ask(word[:])
            if type(reply)is not list or len(reply)!=4 or any(type(v)is not int or v not in (0,1) for v in reply):
                raise ValueError('response')
            x.append(word)
            y.append(reply[:])
            if n!=31:
                a=np.array(word,'i4')
                b=np.array(reply,'i4')
                lib.observe(obj,a.ctypes.data,b.ctypes.data)
    finally:
        lib.dispose(obj)
    return dict(x=x,y=y,events=events,work=dict(zip(fields,stats.tolist())))
