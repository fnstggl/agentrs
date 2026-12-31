"""Fresh finite-beam inference for reset camera tapes."""
import ctypes as ct
import hashlib
import json
import math
import os

import numpy as np

OPEN=[[0,1,2,3,4,5,6,8],[9,1,2,3,4,5,6,8]]
NAMES=['subset_arcs','full_ticks','expansions','expansion_ticks','collapsed',
       'pruned','projection_ticks','projection_candidates']


def _lib():
    lib=ct.CDLL(os.getenv('GIMBAL_RIVAL_LIB','work/.cache/gimbal/rival.so'))
    lib.reconstruct.argtypes=[ct.c_int]+[ct.c_void_p]*6
    lib.reconstruct.restype=None
    return lib


def check(x,y):
    if not 2<=len(x)<=32 or len(x)!=len(y) or x[:2]!=OPEN:
        raise ValueError('order count and openings')
    for u,v in zip(x,y):
        if len(u)!=8 or len(v)!=8 or any(type(t)is not int or not 0<=t<=116 for t in u):
            raise ValueError('commands')
        if any(not math.isfinite(t) or abs(t)>1.e6 for t in v):
            raise ValueError('readings')


def _decode(z):
    m=int(z[0])
    a=z[1:]
    return [m,(a%24).tolist()if m else [],(a//24%2).tolist()if m>=2 else [],
            (a//48).tolist()if m==3 else []]


def solve(x,y):
    check(x,y)
    if len(x)not in (16,32):
        raise ValueError('deadline')
    raw=np.asarray(x,dtype='i4',order='C')
    obs=np.asarray(y,dtype='f8',order='C')
    costs=np.zeros(16,'u8')
    choices=np.zeros((3,13),'i4')
    stats=np.zeros(84,'i4')
    scale=np.zeros(9,'f8')
    lib=_lib()
    lib.reconstruct(len(x),*(v.ctypes.data for v in (raw,obs,costs,choices,stats,scale)))
    result,peak,medoid=map(_decode,choices)
    ledger=dict(zip(NAMES,costs.tolist()))
    ledger.update(bounded=int(costs[15]),peak=peak,medoid=medoid,order=stats[72:].tolist(),law_mass=scale[:4].tolist(),
                  mass=float(scale[4]),peak_loss=float(scale[5]),medoid_gain=float(scale[6]),
                  projected_gain=float(scale[7]),output_loss=float(scale[8]),
                  kept=stats[:72].reshape(3,2,12)[:,0].tolist(),
                  dropped=stats[:72].reshape(3,2,12)[:,1].tolist())
    return result,ledger


def _hash(a):
    return hashlib.sha256(json.dumps(a,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def buyer(ask):
    lib=_lib()
    lib.design.argtypes=[ct.c_int]+[ct.c_void_p]*6
    lib.design.restype=None
    x,y,events=[],[],[]
    names=NAMES+['contexts','query_states','sensor_options','pairs','diversity_skips',
                 'updated_pairs','forecast_ticks','bounded']
    total=np.zeros(len(names),'u8')
    for n in range(32):
        costs=np.zeros_like(total)
        if n<2:
            word=OPEN[n][:]
            forecast=[0.]*8
            info={}
        else:
            inp=np.array(x,'i4')
            obs=np.array(y,'f8')
            chosen=np.zeros(8,'i4')
            estimate=np.zeros(8,'f8')
            details=np.zeros(11,'f8')
            lib.design(n,*(v.ctypes.data for v in (inp,obs,costs,chosen,estimate,details)))
            word,forecast=chosen.tolist(),estimate.tolist()
            info=dict(confidence=float(details[0]),temperature=float(details[1]),
                      mode=int(details[2]),separation=details[3:].tolist())
        total+=costs
        events.append(dict(n=n,forecast=forecast,before=_hash([x,y,word]),
                           counts=costs.tolist(),**info))
        reply=ask(word[:])
        if len(reply)!=8 or any(not math.isfinite(t) or abs(t)>1.e6 for t in reply):
            raise ValueError('response')
        x.append(word)
        y.append(reply)
    return dict(x=x,y=y,events=events,work=dict(zip(names,total.tolist())))
