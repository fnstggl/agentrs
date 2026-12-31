"""Measured prices and signed residual computations with a balanced grouping prior."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from work.route import digest,require
from .interface import validate,check

DELAY = ('Delta','Trend')
DIRECT = [i//6 for i in range(36)]


@lru_cache(1)
def native():
    file = Path(__file__).resolve().parents[1]/'work'/'.cache'/'bitcost'/'swap.so'
    lib = ct.CDLL(str(file))
    i,p = ct.c_int,ct.c_void_p
    lib.bc_search.argtypes = [i,i,p,p,i,i,i,ct.c_uint64,p,p,p]
    lib.bc_search.restype = i
    return lib


def exchange(x,y,kind,chains=32,steps=8192,passes=4):
    n = len(x)
    require(4<=n<=32 and len(y)==n and kind in DELAY,'request')
    require(1<=chains<=128 and 512<=steps<=65536 and 0<=passes<=8,'budget')
    rows = np.zeros((n,11),dtype=np.int32)
    for t,word in enumerate(x):
        validate(word)
        rows[t,0] = len(word)
        rows[t,1:1+len(word)] = word
    t = np.ascontiguousarray(y,dtype=np.float64)
    require(t.shape==(n,) and np.isfinite(t).all(),'prices')
    modes = np.zeros((chains,4,68),dtype=np.int32)
    losses = np.empty((chains,4))
    work = np.zeros(7,dtype=np.int64)
    seed = 556219+n
    bad = native().bc_search(n,1+DELAY.index(kind),rows.ctypes.data,t.ctypes.data,
                       chains,steps,passes,seed,modes.ctypes.data,losses.ctypes.data,work.ctypes.data)
    require(not bad and np.isfinite(losses).all(),'search')
    names = ('proposals','inert','fits','blocks','moves','local','improvements')
    bill = dict(zip(names,work.tolist()),seed=seed,starts=chains,
                sha=digest(modes.tobytes()),values=digest(losses.tobytes()))
    require(bill['fits']==chains+bill['proposals']-bill['inert']+bill['local'],'bill')
    return modes[:,:,:36],modes[:,:,36:36+n],losses,bill


def canonical_groups(groups):
    labels = {}
    return [labels.setdefault(int(i),len(labels)) for i in groups]


def values(x,kind,groups):
    """Direct public hypothesis forecasts, vectorized over words and assignments."""
    g = np.asarray(groups,dtype=int)
    require(g.ndim==2 and g.shape[1]==36 and kind in DELAY,'shape')
    n = len(x)
    last = np.zeros((len(g),n,6),dtype=int)
    prior = np.zeros_like(last)
    out = np.zeros((len(g),n),dtype=int)
    tokens = np.full((n,max(map(len,x))),-1,dtype=int)
    for i,row in enumerate(x):
        tokens[i,:len(row)] = row
    ix,iy = np.arange(len(g))[:,None],np.arange(n)[None,:]
    price = np.array([1+2*t.bit_length() for t in range(31)])
    for a in tokens.T:
        slots = g[:,a//16]
        p = last[ix,iy,slots]
        forecast = p if kind=='Delta' else 2*p-prior[ix,iy,slots]
        out += price[abs(a%16-forecast)]*(a>=0)[None,:]
        prior[ix,iy,slots] = p
        last[ix,iy,slots] = a%16
    return out


def profile(counts,y):
    x = np.array(counts,dtype=float)
    t = np.array(y)
    z = x-x.mean(1,keepdims=True)
    v = (z@(t-t.mean())+(1 if y[0]>=0 else -1))/(1+(z*z).sum(1))
    u = t.mean()-v*x.mean(1)
    loss = ((u[:,None]+v[:,None]*x-t)**2).sum(1)+(v-np.sign(y[0]))**2
    return u,v,loss


def static(x,y):
    bits = np.array([[sum(1+2*abs(z%16-i).bit_length() for z in w)
                      for w in x] for i in range(16)])
    return profile(bits,y)


def fit(x,y):
    check(x,y)
    costs = static(x,y)[2]
    b = int(costs.argmin())
    orig = 'Raw' if y[0]>=0 else 'Reverse'
    out = dict(base=(orig,DIRECT,0,float(costs[0])),static=('Level' if b else orig,DIRECT,b,float(costs[b])))
    work = dict(controls=costs.tolist())
    for k in DELAY:
        v,measured,loss,bill = exchange(x,y,k)
        retain = []
        for j,label in enumerate(('random','short','long','local')):
            i = int(loss[:,j].argmin())
            g = canonical_groups(v[i,j])
            require(np.array_equal(values(x,k,[g])[0],measured[i,j]),'count mismatch')
            cost = float(loss[i,j])
            if label not in out or out[label][-1]>cost:
                out[label] = (k,g,0,cost)
            retain.append(dict(loss=cost,v=g,index=i,
                      unique=len({tuple(canonical_groups(a)) for a in v[:,j]})))
        work[k] = dict(**bill,retain=retain)
    out['protected'] = out['static'] if costs[b]<=.05*len(x) else out['local']
    return out,work
