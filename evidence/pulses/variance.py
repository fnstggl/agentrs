"""Buy reduction in predicted squared error under a linear moment approximation."""
import numpy as np
from .design import reversals,double
from .interface import opening
from .moments import features,solve
from work.route import canonical,digest


def candidates(n):
    rng = np.random.default_rng(172183+n)
    out = rng.integers(64,size=(96,10)).tolist()
    for k in range(16):
        out += [[k,16+k]*5,[k]+[48+k]*9]
    for _ in range(48):
        a,b = rng.choice(16,size=2,replace=False).tolist()
        b += 16*int(rng.integers(2))
        out += [[a,b]*5,[a,b+32]*5,double(a,b)]
    return out


def task():
    r = np.random.default_rng(170623)
    return [r.integers(64,size=int(r.integers(12,17))).tolist() for i in range(96)]


def choose(x,y,goals):
    n = len(x)
    pool = candidates(n)
    p = np.sign(y[0])
    fit = []
    for k in ('Follow','Bridge'):
        mean,f = features(x,k)
        beta,loss,inv = solve(mean,f,p*np.asarray(y),.35)
        base,c = features(pool,k)
        g = goals[k][1]
        shrink = (c@f.T)@inv
        res = c-shrink@f
        cov = res@g.T
        var = np.sum(c*res,axis=1).clip(0)
        reduction = np.mean(cov**2,axis=1)/(var+.35**2)
        fit.append((loss,reduction,p*(base+c@beta),var))
    losses,scores,predicted,variances = map(np.array,zip(*fit))
    weight = np.exp(-(losses-losses.min()).clip(0,100))
    prob = .98*weight/weight.sum()+.01
    score = prob@scores
    j,h = np.argsort(-score,kind='stable')[:2]
    def item(i):
        return dict(index=int(i),word=pool[i],predicted=predicted[:,i].tolist(),
                    variance=variances[:,i].tolist(),utility=float(score[i]))
    return pool[j],dict(n=n,prob=prob.tolist(),scores=losses.tolist(),chosen=item(j),
                        second=item(h),menu=digest(canonical(pool)),count=len(pool))


def probe(ask):
    starters = opening()+reversals()
    goals = {k:features(task(),k) for k in ('Follow','Bridge')}
    x,y,events = [],[],[]
    for i in range(32):
        q,ev = (starters[i],dict(opening=True)) if i<4 else choose(x,y,goals)
        events.append(ev)
        y.append(ask(q))
        x.append(q)
    return dict(x=x,y=y,events=events,work=dict(questions=32,inversions=56,
                proposals=sum(r.get('count',0) for r in events),reference_words=96))
