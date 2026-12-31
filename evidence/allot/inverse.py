"""Same-data dense proposals. Only the two lists and their measured prices."""
import ctypes as ct
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[1]/'work'/'.cache'/'allot'/'inverse.so'
SEED = 411067
DYNAMIC = ('Queue','Flexible')


@lru_cache(1)
def native():
    i,p = ct.c_int,ct.c_void_p
    lib = ct.CDLL(str(LIB))
    lib.inv_score.argtypes = [i,p,p,i,p,p,p,p]
    lib.inv_run.argtypes = [i,p,p,i,i,p,p,p]
    lib.inv_score.restype = lib.inv_run.restype = i
    return lib


def pack(x,y):
    t = np.zeros((len(x),14),np.uint8)
    z = np.ascontiguousarray(y,np.float64)
    if z.shape!=(len(x),) or not np.isfinite(z).all() or not 1<=len(x)<=32:
        raise ValueError('data')
    for i,(a,b) in enumerate(x):
        if max(len(a),len(b))>6 or any(type(j) is not int or not 0<=j<256 for j in a+b):
            raise ValueError('purchase')
        t[i,:2] = len(a),len(b)
        t[i,2:2+len(a)] = a
        t[i,8:8+len(b)] = b
    return t,z


def profile(x,y,kinds,weights):
    t,z = pack(x,y)
    k,w = np.ascontiguousarray(kinds,np.int32),np.ascontiguousarray(weights,np.int32)
    if k.ndim!=1 or w.shape!=(len(k),2,8):
        raise ValueError('models')
    scores = np.empty(len(k))
    counts = np.empty((len(k),len(x)),np.uint8)
    if native().inv_score(len(x),t.ctypes.data,z.ctypes.data,len(k),k.ctypes.data,
                          w.ctypes.data,scores.ctypes.data,counts.ctypes.data):
        raise ValueError('profile')
    return scores,counts


def static(x,y):
    pairs = [(0,0)]+list(product(range(1,8),repeat=2))
    w = np.eye(8,dtype=np.int32)[np.array(pairs)]
    costs,_ = profile(x,y,[0]*len(w),w)
    b = int(costs[1:].argmin())+1
    return dict(base=['Aligned' if y[0]>=0 else 'Reverse',w[0].tolist(),float(costs[0])],
                static=['Binding',w[b].tolist(),float(costs[b])])


def sample(x,y,kind,seed):
    t,z = pack(x,y)
    w = np.empty((4,2,8),np.int32)
    losses = np.empty(5)
    bill = np.zeros(8,np.int64)
    if native().inv_run(len(x),t.ctypes.data,z.ctypes.data,DYNAMIC.index(kind)+1,seed,
                        w.ctypes.data,losses.ctypes.data,bill.ctypes.data):
        raise ValueError('inverse')
    return dict(weights=w.tolist(),losses=losses[:4].tolist(),evidence=float(losses[4]),
                work=bill.tolist(),seed=seed)


def fit(x,y):
    if len(x) not in (16,32) or x[:2]!=[[[],[]],[[0],[0]]]:
        raise ValueError('length')
    options = static(x,y)
    trial = {k:sample(x,y,k,SEED+offset) for offset,k in enumerate(DYNAMIC)}
    for j,name in enumerate(('single','random','tempered','center')):
        if j==0:
            k = DYNAMIC[SEED%2]
        elif j==3:
            k = max(trial,key=lambda a:trial[a]['evidence'])
        else:
            k = min(trial,key=lambda a:trial[a]['losses'][j])
        options[name] = [k,trial[k]['weights'][j],trial[k]['losses'][j]]
    limit = 1.5 if len(x)==16 else 2.5
    chosen = 'base' if options['base'][2]<=limit else 'static' if (
        options['static'][2]<=limit or options['static'][2]<options['tempered'][2]) else 'center'
    options['protected'] = options[chosen]
    return options,dict(choice=chosen,trials=trial,static=50)
