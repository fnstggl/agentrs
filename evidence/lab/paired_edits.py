"""Propose paired substitutions in interval programs using only public replies."""
from itertools import combinations
import numpy as np
from work.route import digest
from .interval_fit import TERMS,WIRES,FIXED,native,fingerprint,select
from .intervals import expression
from .rollup import check

SHORT = sum(type(t) is int or all(type(x) is int for x in t[1:]) for t in TERMS)
SITES = tuple(combinations(range(4),2))
K = 16


def signals(x,terms):
    a = np.asarray(x)
    check(a.dtype.kind=='i' and a.ndim==3 and a.shape[1:]==(8,6) and 1<=len(a)<=32)
    check(a.min()>=-3 and a.max()<=3 and terms in (SHORT,len(TERMS)))
    return np.ascontiguousarray(np.stack([expression(t,a) for t in TERMS[:terms]]),dtype=np.int16)


def evaluate(values,y,rows):
    """Both paid error sums. Same checked kernel as the open optimizer."""
    observed = np.ascontiguousarray(y,dtype=np.int16)
    check(values.dtype==np.int16 and values.ndim==3 and values.flags.c_contiguous)
    check(observed.shape==values.shape[1:] and observed.shape[1]==8 and np.abs(observed.astype(int)).max()<=144)
    check(rows.ndim==2 and rows.shape[1]==6 and rows.dtype.kind=='i')
    check(rows.min()>=-1 and rows.max()<len(values))
    edits = np.ascontiguousarray(rows,dtype=np.int32)
    out = np.empty((len(edits),2),dtype=np.int32)
    check(native()(len(values),observed.size,len(edits),values.ctypes.data,
                   observed.ctypes.data,edits.ctypes.data,out.ctypes.data)==0)
    return out


def execute(values,rows):
    """Unsigned effects for a batch of edits with unchanged wiring."""
    r,s = rows[0,4:]
    check(np.all(rows[:,4:]==(r,s)) and -1<=r<=1 and -1<=s<=2)
    check(rows[:,:4].min()>=0 and rows[:,:4].max()<len(values))
    g,p,h,q = values[rows[:,:4].T]
    z = np.empty_like(p)
    a = b = 0
    for j in range(p.shape[-1]):
        u = p[:,:,j]+np.where(g[:,:,j]>(a,b,0)[r],0,a)
        v = q[:,:,j]+np.where(h[:,:,j]>(a,b,u,0)[s],0,b)
        z[:,:,j] = u-v
        a,b = u,v
    return z


def changes(parent,site,choices):
    out = np.tile(parent,(len(choices),1))
    if site==4:
        out[:,4:] = choices
    else:
        out[:,site] = choices
    return out


def seed(values,y):
    check(len(values)==SHORT)
    cost = evaluate(values,y,FIXED)
    i,loss = select(cost)
    current = FIXED[i].copy()
    receipt = [[i,loss,fingerprint(cost)]]
    for site in (1,3,0,2,4):
        candidates = changes(current,site,WIRES if site==4 else np.arange(SHORT))
        cost = evaluate(values,y,candidates)
        j,best = select(cost)
        check(best<=loss)
        receipt.append([j,best,fingerprint(cost)])
        if best<loss:
            current,loss = candidates[j].copy(),best
    return current,loss,receipt


def options(values,y,parent,site,rng):
    rows = changes(parent,site,np.arange(len(values)))
    costs = evaluate(values,y,rows)
    order = np.argsort(costs.min(1),kind='stable')
    seen = {values[parent[site]].tobytes()}
    unique = []
    for i in order:
        key = values[i].tobytes()
        if key not in seen:
            unique.append(i)
            seen.add(key)
    check(len(unique)>=K)
    ids = rng.permutation(np.r_[unique[:12],rng.choice(unique[12:],4,replace=False)])
    best,loss = select(costs)
    return ids,dict(single=best,loss=loss,costs=fingerprint(costs),unique=len(unique))


def joint(parent,sites,ids):
    a,b = sites
    check(0<=a<b<=3 and np.shape(ids)==(2,K))
    result = np.tile(parent,(K*K,1))
    result[:,a] = np.repeat(ids[0],K)
    result[:,b] = np.tile(ids[1],K)
    return result


def predicts(values,y,rows,fresh):
    costs = evaluate(values,y,rows)
    sign = np.where(costs[:,0]<=costs[:,1],1,-1)
    z = execute(fresh,rows)*sign[:,None,None]
    return z,dict(errors=fingerprint(costs),signs=''.join('+' if s==1 else '-' for s in sign),
                  forecast=digest(z.astype('<i2').tobytes()))
