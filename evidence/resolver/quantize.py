"""Approximate a distribution of programs with integer mass and one final quantizer."""
from collections import Counter
import numpy as np
from work.route import require

UNIT = 120


def distribute(old,take):
    x = np.array(old,int)*(UNIT-take)
    w = x//UNIT
    j = np.argsort(-(x%UNIT),kind='stable')[:int(UNIT-take-w.sum())]
    w[j]+=1
    return [*map(int,w),int(take)]


def insert(g,q,v,w,meter):
    # Minimize the objective along every line from the current mixture to one term.
    d = g.diagonal()
    meter['offers']+=len(d)
    if not v:
        return [int(np.argmin(d-2*q))],[UNIT]
    u = np.array(w)/UNIT
    z = u@g[v]
    size = float(z[v]@u)
    dot = q-z+(size-q[v]@u)
    norm = d-2*z+size
    alpha = np.divide(dot,norm,out=np.zeros_like(dot),where=norm>1.e-14)
    alpha = np.clip(alpha,0,1)
    gain = 2*alpha*dot-alpha**2*norm
    i = int(gain.argmax())
    if gain[i]<=1.e-13:
        return v,w
    return v+[i],distribute(w,max(1,int(UNIT*alpha[i]+.5)))


def transfer(g,q,v,w,meter):
    a = np.array(w)
    k = g[np.ix_(v,v)]
    curv = np.diag(k)[:,None]+np.diag(k)-2*k
    moves = []
    for _ in range(32):
        grad = k@a-UNIT*q[v]
        diff = grad[:,None]-grad
        t = np.divide(diff,curv,out=np.zeros_like(diff),where=curv>1.e-14)
        shift = np.clip(np.floor(t+.5).astype(int),0,a[:,None])
        gain = shift*(2*diff-shift*curv)
        meter['pairs']+=len(v)**2
        i,j = np.unravel_index(gain.argmax(),gain.shape)
        if gain[i,j]<1.e-9:
            break
        n = int(shift[i,j])
        a[i]-=n
        a[j]+=n
        moves.append([int(i),int(j),n])
    return a.tolist(),moves


def optimize(g,q,target,limit=12,warm=None,fixed=False):
    n = len(q)
    require(g.shape==(n,n) and limit in (6,12),'dictionary')
    v,w = (list(warm),[20]*6) if warm is not None else ([],[])
    meter = Counter()
    stages = []
    best = None
    def record():
        nonlocal best
        u = np.array(w)/UNIT
        loss = float(target+u@g[np.ix_(v,v)]@u-2*u@q[v])
        require(loss>=-1.e-9 and sum(w)==UNIT and min(w)>=0,'objective')
        if best is None or loss<best[0]-1.e-13:
            best = (loss,v.copy(),w.copy())
        stages.append([loss,v.copy(),w.copy()])
    if v:
        record()
    if fixed:
        cur = np.zeros(n)
        for j in range(1,limit+1):
            s = int((g.diagonal()+2*cur-2*j*q).argmin())
            meter['offers']+=n
            v.append(s)
            cur+=g[s]
        w = [UNIT//limit]*limit
        record()
    else:
        while len(v)<limit:
            new,weights = insert(g,q,v,w,meter)
            if len(new)==len(v):
                break
            v,w = new,weights
            record()
    moves = []
    for _ in range(10):
        altered = []
        transfers = []
        if not fixed:
            w,transfers = transfer(g,q,v,w,meter)
        residual = np.array(w)@g[v]-UNIT*q
        for j,old in enumerate(v):
            if w[j]==0:
                continue
            a = w[j]*g.diagonal()+2*(residual-w[j]*g[old])
            i = int(a.argmin())
            meter['replacements']+=n
            if a[i]<a[old]-1.e-10:
                v[j]=i
                residual+=w[j]*(g[i]-g[old])
                altered.append([j,i])
        moves.append(dict(transfers=transfers,changes=altered))
        record()
        if not altered and not transfers:
            break
    loss,v,w=best
    return dict(loss=loss,v=v,w=w,stages=stages,moves=moves,work=dict(meter))
