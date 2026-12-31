"""Conventional inversion of nested order statistics from noisy paid replies."""
import ctypes as ct
from functools import lru_cache
import math
import os

import numpy as np


OPEN=[[0]*35,[7]*35]
WIDTHS={3:[128,256,384],5:[512,2048,3072,4096,384]}
METERS=['group_count','partial_nodes','partial_trials','partial_conflicts','final_nodes',
        'node_cut','final_trials','final_conflicts','duplicate_admissions','beam_insertions']
LOG_ODDS=math.log(133.)


@lru_cache(None)
def library():
    lib=ct.CDLL(os.environ.get('DESPIKE_RIVAL_LIB','work/.cache/despike/rival.so'))
    lib.beam.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]+[ct.c_void_p]*3
    lib.beam.restype=ct.c_int
    return lib


def check(x,y):
    if type(x)is not list or type(y)is not list or len(x)!=len(y) or x[:2]!=OPEN:
        raise ValueError('history')
    if not 3<=len(x)<=32:
        raise ValueError('orders')
    for seq,size in ((x,35),(y,4)):
        if any(type(w)is not list or len(w)!=size or
               any(type(j)is not int or not 0<=j<=7 for j in w) for w in seq):
            raise ValueError('samples')
    return np.array(x,'i4'),np.array(y,'i4')


def windows(x):
    return np.lib.stride_tricks.sliding_window_view(np.asarray(x,'u1'),32,axis=1)[:,:,::-1].reshape(-1,32)


def encode(group):
    return tuple(sorted(tuple(sorted(sub)) for sub in group))


def unpack(spec):
    return [list(v) for v in spec]


SINGLE=[((j,),) for j in range(32)]


def predict(items,t):
    """Candidate by observation, before fitting the sign."""
    a=np.empty((len(items),len(t)),'u1')
    for size in (1,3,5):
        ix=[j for j,u in enumerate(items) if len(u)==size]
        if not ix:
            continue
        if size==1:
            a[ix]=t[:,[items[j][0][0] for j in ix]].T
        else:
            for k in range(0,len(ix),64):
                sel=ix[k:k+64]
                keys=np.asarray([items[j] for j in sel])
                u=t.T[keys]
                v=np.partition(u,keys.shape[2]//2,axis=2)[:,:,keys.shape[2]//2,:]
                a[sel]=np.partition(v,size//2,axis=1)[:,size//2,:]
    return a


def raw_beam(x,y,sign,g,widths):
    limit=np.array(widths,'i4')
    if g not in (3,5) or limit.shape!=(g,) or not np.all((0<limit)&(limit<=8192)):
        raise ValueError('beam widths')
    if (x.dtype!=np.int32 or y.dtype!=np.int32 or not x.flags.c_contiguous or
            not y.flags.c_contiguous or not 3<=len(x)<=32 or x.shape!=(len(x),35)
            or y.shape!=(len(x),4) or x.min()<0 or x.max()>7 or y.min()<0 or y.max()>7):
        raise ValueError('native history')
    dest=np.empty((int(limit[-1]),16),'i4')
    work=np.zeros(16,'u8')
    n=library().beam(len(x),x.ctypes.data,y.ctypes.data,int(sign),g,
                     limit.ctypes.data,dest.ctypes.data,work.ctypes.data)
    if not 0<n<=len(dest):
        raise ValueError('beam size')
    log=dict(zip(METERS,work[:10].tolist(),strict=True))
    log.update(sign=int(sign),branches=g,capacity=limit.tolist(),sizes=work[10:10+g].tolist(),
               score=int(dest[0,0]),observations=4*(len(x)-2))
    rows=[encode(row) for row in dest[:n,1:].reshape(n,g,-1).tolist()]
    return rows,dest[:n,0],log


def sign_errors(raw,replies):
    y=np.ravel(replies)
    return np.column_stack(((raw!=y).sum(1),(raw!=(7-y)).sum(1)))


def parts(x,y,widths):
    samples,replies=check(x,y)
    t=windows(samples)
    ctrl=sign_errors(t.T,replies)
    # A reliable simple fit must work beyond the two common openings.
    control_errors=sign_errors(t[8:].T,replies[2:])
    best=int(control_errors.min())
    budget=len(t)-8
    stop=budget>=24 and best*5<=budget
    work=dict(stop=stop,lag_error=best,control_ticks=32*len(t),searches=[])
    pool=dict.fromkeys(SINGLE)
    if not stop:
        initial=sign_errors(t[:8,:1].T,replies[:2])[0]
        signs=[int(initial.argmin())] if abs(int(initial[0]-initial[1]))>=3 else [0,1]
        for sign in signs:
            for g in (3,5):
                rows,hit,log=raw_beam(samples,replies,sign,g,widths[g])
                pool.update(dict.fromkeys(rows))
                work['searches'].append(log)
    items=list(pool)
    raw=predict(items,t)
    errors=sign_errors(raw,replies)
    if not np.array_equal(ctrl,errors[:32]):
        raise ValueError('lag readout')
    work.update(verification_ticks=int(raw.size),survivors=len(items),
                best_lag=int(np.argmin(ctrl)//2),complete=False)
    # All likelihoods are conditional on surviving support. Lower scores win.
    return items,errors,work


def log_prior(model):
    if len(model)==1:
        return math.log(.2 if model[0][0]==0 else .1/31)
    g=len(model)
    count=math.perm(32,15)//(math.factorial(15//g)**g*math.factorial(g))
    return math.log(.1/count)


def distribution(items,errors):
    prior=np.asarray([log_prior(t)for t in items])
    score=prior[:,None]-LOG_ODDS*errors
    p=np.exp(score-score.max())
    return p/p.sum()


def utility(items,p,errors):
    head=errors.argmin(1)
    largest=np.unravel_index(np.argmax(p),p.shape)
    if p[largest]>=.5 and head[largest[0]]==largest[1]:
        return int(largest[0]),dict(dominant=True,synthetic_ticks=0)
    r=np.random.default_rng(892611)
    data=r.integers(8,size=(64,63))
    carry=r.random((32,63))<.65
    for j in range(1,63):
        data[32:,j]=np.where(carry[:,j],data[32:,j-1],data[32:,j])
    raw=predict(items,windows(data))
    post=np.empty((8,raw.shape[1]))
    for j in range(8):
        post[j]=p[:,0]@(raw==j)+p[:,1]@(raw==7-j)
    votes=np.where(head[:,None],7-raw,raw)
    expected=post[votes,np.arange(raw.shape[1])].mean(1)
    best=int(np.argmax(expected))
    return best,dict(dominant=False,synthetic_ticks=int(raw.size),
                     utility=float(expected[best]),pointwise=float(post.max(0).mean()))


def solve(x,y):
    if len(x) not in (16,32):
        raise ValueError('fit deadline')
    items,err,work=parts(x,y,WIDTHS)
    p=distribution(items,err)
    winner,log=utility(items,p,err)
    best=int(np.argmin(err)//2)
    work.update(log,peak=unpack(items[best]),minimum=int(err.min()),
                selected_error=int(err[winner].min()),sign=int(err[winner].argmin()),
                ties=int(np.count_nonzero(err.min(1)==err.min())),
                masses=[float(p[[i for i,item in enumerate(items) if len(item)==g]].sum())
                        for g in (1,3,5)],mode_mass=float(p.max()))
    return unpack(items[winner]),work


def buyer(ask):
    if __package__:
        from .rival_buyer import run
    else:
        from rival_buyer import run
    return run(ask)
