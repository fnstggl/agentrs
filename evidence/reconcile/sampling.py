"""Permutation particle inference and public posterior-predictive projection."""
import ctypes as ct
from functools import lru_cache
import os
from time import process_time

import numpy as np


LAWS = ('direct', 'range', 'peak')
LEVELS = np.array([[4,4,4,4], [4,6,4,2], [1,3,5,7]], dtype=np.float64)
IDS = np.arange(9)
SEED = 9390621
PARTICLES = 128
PROXY_SEED = 9390711
PROXY_COUNT = 1024
WORK = ('log_evidence', 'log_start', 'final_ess', 'lowest_ess', 'resampling',
        'sweeps', 'status_gibbs', 'one_mask', 'double_mask', 'dp_edges',
        'edge_potentials', 'likelihood_ratios', 'draws', 'direct_states')


@lru_cache(1)
def _native():
    run = ct.CDLL(os.environ['RECONCILE_SAMPLING_LIB']).reconcile_draw
    ptr = ct.c_void_p
    run.argtypes = [ptr,ptr,ct.c_int,ct.c_uint64,ptr,ptr,ptr]
    run.restype = ct.c_int
    return run


def _check(x):
    a = np.asarray(x)
    if (a.ndim != 3 or a.shape[1:] != (4,9) or a.dtype.kind not in 'iu'
            or np.any(a > 3) or np.any(a < 0)):
        raise ValueError('expect H,X,Y,B with nine levels in 0..3 per field')
    return np.ascontiguousarray(a, dtype=np.uint8)


def _public(x, paid):
    if (len(x) != 48 or np.any(x[0]) or np.any(x[1] != 3) or not 2 <= len(paid) <= 32 or
            [i for i,_ in paid[:2]] != [0,1] or paid[0][1] == paid[1][1] or
            len({i for i,_ in paid}) != len(paid) or
            any(not isinstance(i,(int,np.integer)) or not 0 <= i < 48 or v not in (0,1)
                for i,v in paid)):
        raise ValueError('invalid unique purchase history or opening')
    z = np.full(46,-1,np.int8)
    for i,v in paid[2:]:
        z[int(i)-2] = int(v != paid[1][1])
    return z


def _posterior(x, z, n=PARTICLES):
    raw = np.empty((1+6*n,19),np.uint8)
    logw = np.empty(len(raw))
    costs = np.zeros((6,len(WORK)))
    run = _native()
    k = run(x.ctypes.data,z.ctypes.data,n,SEED,raw.ctypes.data,logw.ctypes.data,costs.ctypes.data)
    if k != len(logw) or not np.isfinite(logw).all() or not np.isfinite(costs).all():
        raise ArithmeticError('failed assignment sampler')
    if np.any(raw[:,0]>2) or np.any(np.sort(raw[:,1:].reshape(-1,9),axis=1) != IDS):
        raise ArithmeticError('invalid assignment draw')
    mass = np.exp(logw - logw.max())
    mass /= mass.sum()
    merged = {}
    for b,v in zip(raw,mass,strict=True):
        if v > 0:
            key = b.tobytes()
            merged[key] = merged.get(key,0.)+float(v)
    support = []
    for key,w in merged.items():
        law,*perm = key
        support.append([[LAWS[law],perm[:9],perm[9:] if law else []],w])
    weights = np.array(list(merged.values()))
    bills = [dict(zip(WORK,row[:4].tolist()+row[4:].astype(int).tolist(),strict=True))
             for row in costs]
    work = dict(parts=dict(zip(('installed','direct','range0','range1','peak0','peak1'),
                               bills,strict=True)), native_seed=SEED, particles=n,
                unique=len(merged), underflow_draws=int(np.count_nonzero(mass==0)),
                identity_mass=float(mass[0]), largest_weight=float(weights.max()),
                law_mass=np.bincount(raw[:,0],weights=mass,minlength=3).tolist())
    return support,work


def _draw_proxy(support):
    """Draw inputs only. No proxy labels are returned or used in the objective."""
    rng = np.random.default_rng(PROXY_SEED)
    mass = np.array([w for _,w in support])
    src = rng.choice(len(support),size=PROXY_COUNT,p=mass/mass.sum())
    laws = np.array([LAWS.index(spec[0]) for spec,w in support])[src]
    p = np.array([spec[1] for spec,w in support])[src]
    q = np.array([spec[2] or IDS.tolist() for spec,w in support])[src]
    a = rng.integers(4,size=(PROXY_COUNT,4,9),dtype=np.uint8)
    ix = np.arange(PROXY_COUNT)[:,None]
    value = a[ix,1,p].astype(np.int16)
    r,h = laws == 1,laws == 2
    value[r] = abs(value[r] - a[ix,2,q][r])
    value[h] = np.maximum(value[h], a[ix,0,q][h])
    driven = ((rng.integers(2,size=(PROXY_COUNT,1)) == 1) &
              (rng.integers(5,size=(PROXY_COUNT,9)) < 3))
    u = rng.integers(16,size=(PROXY_COUNT,9,1))
    fresh = np.sum(u >= LEVELS[laws].cumsum(axis=1)[:,None,:],axis=-1)
    a[:,3] = np.where(driven,value,fresh)
    return a


def _mix(support,x,*,pool=False,decisions=False):
    """For fresh reports include the law-dependent B marginal in both classes."""
    b = x[:,3]
    linked, unrelated = np.zeros((2,len(x)))
    d = np.empty((len(support),len(x)), bool) if decisions else None
    for k,law in enumerate(LAWS):
        group = [j for j,(s,w) in enumerate(support) if s[0]==law]
        level = LEVELS[k][b]
        marginal = np.prod(level/16.,axis=1)
        factor = 1+24./level
        for start in range(0,len(group),64):
            indices = group[start:start+64]
            p = np.array([support[j][0][1] for j in indices])
            mass = np.array([support[j][1] for j in indices])
            value = x[:,1][:,p]
            if k:
                q = np.array([support[j][0][2] for j in indices])
                z = x[:,2 if k == 1 else 0][:,q]
                value = abs(value.astype(np.int16)-z) if k == 1 else np.maximum(value,z)
            hit = value == b[:,None,:]
            lr = .4**9 * np.prod(np.where(hit,factor[:,None,:],1.),axis=-1)
            if pool:
                linked += (lr/(1+lr)) @ mass
            else:
                linked += (lr @ mass)*marginal
                unrelated += mass.sum()*marginal
            if decisions:
                d[indices] = lr.T >= 1.
    return (linked if pool else linked/(linked+unrelated)),d


def estimate(x,paid):
    """Return one legal D01 specification, a prediction mixture and fit counters."""
    start = process_time()
    a = _check(x)
    z = _public(a,paid)
    support,work = _posterior(a[2:],z)
    t = process_time()
    hold,_ = _mix(support,a[2:],pool=True)
    pool = [None,None]+[float(h) if state < 0 else None for h,state in zip(hold,z,strict=True)]
    proxy = _draw_proxy(support)
    probability,d = _mix(support,proxy,decisions=True)
    score = np.where(d,probability,1-probability).mean(axis=1)
    chosen = int(score.argmax())
    spec = tuple(support[chosen][0])
    data = dict(support=support,pool=pool)
    work.update(cpu_sampler=t-start,cpu_projection=process_time()-t,
                paid=len(paid),ordinary_links=int((z==1).sum()),unknown=int((z<0).sum()),
                proxy_seed=PROXY_SEED,proxy_count=PROXY_COUNT,
                projection_ratios=(46+PROXY_COUNT)*len(support),
                selected=chosen,expected_proxy_accuracy=float(score[chosen]))
    return spec,data,work


def predict(sufficient_data,test_x):
    """Natural match probabilities on independent ordinary records, before coding."""
    return _mix(sufficient_data['support'],_check(test_x))[0]
