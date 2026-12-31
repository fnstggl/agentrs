"""Fresh and refitted Static quality on separate synthetic Flow histories."""
from collections import Counter
from math import comb,sqrt,log,expm1
import json
import sys
import time
import numpy as np
if __package__:
    try:
        from . import flow
    except ImportError:
        from .. import flow
else:
    import flow

N=2048
SEED=174562842
AVAILABLE=np.arange(256)[:,None]>>np.arange(8)&1
NAMES=AVAILABLE.sum(1)
MASSES=np.array([0.,*(1/510+(1/(6*comb(8,int(m))) if 2<=m<=4 else 0.) for m in NAMES[1:])])
SUB=np.bitwise_and.outer(np.arange(256),np.arange(256))==np.arange(256)[None,:]
MOMENT=np.zeros((9,7,7))
for m in range(1,9):
    for n in range(7):
        probabilities=np.array([comb(n,i)*(1/m)**i*(1-1/m)**(n-i) for i in range(n+1)])
        MOMENT[m,n]=np.abs(np.arange(7)[:,None]-np.arange(n+1))@probabilities


def ensure(v):
    if not v:
        raise ValueError('inconsistent synthetic evidence')


def tallies(rows):
    arr=np.array(rows)
    ensure(arr.shape==(6,8) and np.all(np.sort(arr)==np.arange(8)))
    a=arr.argsort(1)
    choice=np.where(AVAILABLE[None,:,:],a[:,None,:],9).argmin(2)
    return (choice[:,:,None]==np.arange(8)).sum(axis=0)


def conditional(x,y,q):
    # Count known claims at each menu without matching individual paths.
    need=Counter({255:6})
    fixed=np.zeros((256,8),int)
    for m,obs in zip(x,y,strict=True):
        if need[m]:
            residual=obs-fixed[m]
            ensure(residual.min()>=0 and residual.sum()==need[m])
            need[m]=0
            ids=np.flatnonzero(SUB[m])
            fixed[ids]+=AVAILABLE[ids]*residual
            for i in np.flatnonzero(residual):
                need[m^(1<<int(i))]+=int(residual[i])
    fixed[NAMES==1]=6*AVAILABLE[NAMES==1]
    unresolved=6-fixed.sum(1)
    extra=q-fixed
    ensure(extra.min()>=0 and np.all(0<=unresolved) and not unresolved[x].any())
    cost=MOMENT[NAMES[:,None],unresolved[:,None],extra]*AVAILABLE
    return (MASSES@cost.sum(1))/12,fixed,unresolved


def heads(raw,observed,masks,fixed,unknown):
    # Full fit under all eight possible rotations. Also lower bound
    # other residuals using only masses fixed by the 16-order prefix.
    shifted=raw[masks][:,(np.arange(8)-np.arange(8)[:,None])%8]
    errors=np.abs(shifted-observed[:,None,:]).sum((0,2))
    excess=(shifted*(1-AVAILABLE[masks,None,:])).sum(2)
    deficit=np.maximum(fixed[masks,None,:]-shifted,0).sum(2)
    lower=2*np.maximum(excess,deficit).sum(0)
    ensure((errors>=lower).all() and errors[0]<=2*unknown[masks].sum())
    margin=int(lower[1:].min()-2*unknown[masks].sum())
    return errors,margin


def unit(rng):
    actual=tallies(rng.random((6,8)).argsort(1))
    rot=int(rng.integers(8))
    shown=np.roll(actual,rot,axis=1).tolist()
    tape=flow.buyer(lambda w:shown[w[2]])
    x=np.array(tape['x'])[:,2]
    ensure(np.array_equal(tape['y'],np.asarray(shown)[x]))
    obs=actual[x]
    measurements=[]
    for n in (16,32):
        fit,work=flow.solve(tape['x'][:n],tape['y'][:n])
        ensure(fit[0]==0 and work['posterior'])
        h=tallies(fit[1])
        ensure(np.array_equal(h[x[:n]],obs[:n]))
        loss,fixed,unknown=conditional(x[:n],obs[:n],h)
        ensure(abs(1-loss-work['expected'])<2.e-12)
        true_loss=(np.abs(h-actual).sum(1)@MASSES)/12
        measurements.extend((loss,true_loss))
        if n==16:
            scores,margin=heads(h,obs,x,fixed,unknown)
            offset=int(np.roll(scores,rot).argmin())
            forecast=np.roll(h,offset-rot,axis=1)
            refit=(np.abs(forecast-actual).sum(1)@MASSES)/12
    return (*measurements,refit,int(offset!=rot),margin)


def bounds(x,alpha):
    # Two-sided from the union of two one-sided empirical Bernstein bounds.
    r=sqrt(2*x.var(ddof=1)*log(4/alpha)/len(x))+7*log(4/alpha)/(3*(len(x)-1))
    return [float(max(x.mean()-r,0)),float(min(x.mean()+r,1))]


def run():
    r=np.random.default_rng(SEED)
    data=np.array([unit(r) for _ in range(N)])
    f16,a16,f32,a32,refit,changes,margins=data.T
    gap=refit-a32
    plus=bounds(np.maximum(0,gap),.02)
    minus=bounds(np.maximum(0,-gap),.02)
    ensure(changes.sum()==0)
    return dict(seed=SEED,n=N,conditional_q=[float(1-x.mean()) for x in (f16,f32)],
                integrated_q=[float(1-x.mean()) for x in (a16,refit,a32)],
                changes=int(changes.sum()),positive_margin=int((margins>0).sum()),
                min_margin=int(margins.min()),shift_rate_upper=float(-expm1(log(.01)/N)),
                paired_gap=float(gap.mean()),regressions=int((gap<0).sum()),
                gap_95=[plus[0]-minus[1],plus[1]-minus[0]],
                above_target=int((gap>=1/18).sum()))


if __name__=='__main__':
    start=time.process_time()
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-start,file=sys.stderr)
