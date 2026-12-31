"""Compare complete reservation assignments on the measured price profile."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from work.route import digest,require
from .interface import validate,check

DELAY = ('Coupled','Handoff')
DIRECT = [[0,1] for _ in range(24)]


@lru_cache(1)
def native():
    file = Path(__file__).resolve().parents[1]/'work'/'.cache'/'makespan'/'swap.so'
    lib = ct.CDLL(str(file))
    i,p = ct.c_int,ct.c_void_p
    lib.ms_search.argtypes = [i,i,p,p,i,i,i,ct.c_uint64,p,p,p]
    lib.ms_search.restype = i
    return lib


def exchange(x,y,kind,chains=32,steps=8192,passes=3):
    n = len(x)
    require(3<=n<=32 and len(y)==n and kind in DELAY,'request')
    require(1<=chains<=128 and 512<=steps<=65536 and 0<=passes<=8,'budget')
    rows = np.zeros((n,11),dtype=np.int32)
    for t,word in enumerate(x):
        validate(word)
        rows[t,0] = len(word)
        rows[t,1:1+len(word)] = word
    t = np.ascontiguousarray(y,dtype=np.float64)
    require(t.shape==(n,) and np.isfinite(t).all(),'prices')
    modes = np.zeros((chains,4,56),dtype=np.int32)
    losses = np.empty((chains,4))
    work = np.zeros(7,dtype=np.int64)
    seed = 911239+n
    bad = native().ms_search(n,1+DELAY.index(kind),rows.ctypes.data,t.ctypes.data,
                       chains,steps,passes,seed,modes.ctypes.data,losses.ctypes.data,work.ctypes.data)
    require(not bad and np.isfinite(losses).all(),'search')
    names = ('proposals','inert','fits','blocks','moves','local','improvements')
    bill = dict(zip(names,work.tolist()),seed=seed,starts=chains,
                sha=digest(modes.tobytes()),values=digest(losses.tobytes()))
    require(bill['fits']==chains+bill['proposals']-bill['inert']+bill['local'],'bill')
    return modes[:,:,:24],modes[:,:,24:24+n],losses,bill


def canonical_groups(codes):
    labels = {}
    return [[labels.setdefault(i,len(labels)) for i in divmod(int(z),8)] for z in codes]


def values(x,kind,groups):
    g = np.asarray(groups,dtype=int)
    require(g.shape==(len(groups),24,2) and kind in DELAY,'assignments')
    n = len(x)
    end = np.zeros((len(g),n,8),dtype=int)
    tokens = np.full((n,max(map(len,x))),-1,dtype=int)
    for i,row in enumerate(x):
        tokens[i,:len(row)] = row
    ix,iy = np.arange(len(g))[:,None],np.arange(n)[None,:]
    high = np.zeros((len(g),n),dtype=int)
    for a in tokens.T:
        u,v = g[:,a//8].transpose(2,0,1)
        d = np.where(a<0,0,a%8+1)
        first,second = end[ix,iy,u],end[ix,iy,v]
        if kind=='Coupled':
            left = done = np.maximum(first,second)+2*d
        else:
            left = first+d
            done = np.maximum(left,second)+d
        end[ix,iy,u],end[ix,iy,v] = left,done
        high = np.maximum(high,done)
    return high


def profile(counts,y):
    x = np.array(counts,dtype=float)
    t = np.array(y)
    z = x-x.mean(1,keepdims=True)
    v = (z@(t-t.mean())+(1 if y[0]>=0 else -1))/(1+(z*z).sum(1))
    u = t.mean()-v*x.mean(1)
    loss = ((u[:,None]+v[:,None]*x-t)**2).sum(1)+(v-np.sign(y[0]))**2
    return u,v,loss


def static(x,y):
    def completion(w,bit):
        end = [0,0]
        for token in w:
            i = (token//8 >> bit)&1 if bit>=0 else 0
            end[i] += 2*(1+token%8)
        return max(end)
    t = [[completion(w,bit) for w in x] for bit in range(-1,5)]
    return profile(t,y)


def fit(x,y):
    check(x,y)
    costs = static(x,y)[2]
    b = int(costs.argmin())
    orig = 'Serial' if y[0]>=0 else 'Invert'
    out = dict(base=(orig,DIRECT,0,float(costs[0])),static=('Lane' if b else orig,DIRECT,max(b-1,0),float(costs[b])))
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
                      unique=len({tuple(map(tuple,canonical_groups(a))) for a in v[:,j]})))
        work[k] = dict(**bill,retain=retain)
    out['protected'] = out['static'] if costs[b]<=.03*len(x) else out['local']
    return out,work
