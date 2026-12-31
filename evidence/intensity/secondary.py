"""Separate bought histories for portability and delayed disclosure."""
import numpy as np
from . import host,port
from .records import FIRST,read,archive,measure,require,eligible,digest,canonical
from .grade import grade_one

RECEIVER=611400
LATE=611500


def target(g,k):
    sp,h=host.device(g,k)
    if RECEIVER<=g<RECEIVER+8 and k in ('Window','Motion','Rebind'):
        original,cal=host.device(g-RECEIVER+FIRST,k)
        sp=[[m,other[1],w] for (m,d,w),other in zip(sp,original)]
        h=-np.sign(cal[1])*h*np.sign(h[1])
    return sp,h


def settings(kind):
    if kind=='recipient':
        return port.OPEN+np.random.default_rng(5917).integers(1,4097,(10,8)).tolist()
    require(kind=='delay','source')
    pulse=np.random.default_rng(10535).integers(1,4097,22)
    return port.OPEN+[[int(z)]+[0]*7 for z in pulse]+np.random.default_rng(99171).integers(1,4097,(8,8)).tolist()


def buy(kind,g,k):
    sp,h=target(g,k)
    def order():
        x,y,seals=[],[],[]
        for z,w in zip(host.noise(g),settings(kind)):
            port.word(w)
            x.append(w)
            seals.append(digest(canonical([x,y])))
            y.append((host.response(sp,h,[w])[0]+z).tolist())
        return x,y,seals
    (x,y,seals),c=measure(order)
    return dict(g=g,k=k,x=x,y=y,sha=digest(canonical([x,y])),bill=port.price(len(x)),cost=c,
                seals=seals,ok=eligible(c))


def assess(t,z,kind):
    g,k=t['g'],t['k']
    require((z['g'],z['k'],z['sha'])==(g,k,t['sha']),'secondary join')
    goal=host.goals(g)
    gold=host.response(*target(g,k),goal)
    def scores(m):
        if kind=='recipient':
            return (12,)
        return (16,32) if m=='frozen' else (32,)
    grades={m:{n:grade_one(t,v,n,goal,gold) for n in scores(m)} for m,v in z['arms'].items()}
    return dict(g=g,k=k,sha=t['sha'],arms=grades,goal=digest(goal.astype('<i4').tobytes()),
                gold=digest(gold.astype('<f8').tobytes()))


def judge(kind):
    start=RECEIVER if kind=='recipient' else LATE
    t,z=read('buy-'+kind,start),read(kind,start)
    def run(g,k):
        a,c=measure(assess,t[g,k],z[g,k],kind)
        return dict(a,cost=c)
    archive('grade-'+kind,run,start=start)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        for kind in sys.argv[1:]:
            judge(kind)
    else:
        for kind,start in [('recipient',RECEIVER),('delay',LATE)]:
            archive('buy-'+kind,lambda g,k:buy(kind,g,k),start=start)
