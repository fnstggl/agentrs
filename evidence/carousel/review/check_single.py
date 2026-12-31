"""Synthetic pulse-buyer smoke logs and exact conditional candidate check."""
from itertools import product
import json
from math import prod
from random import Random
import sys
import time
import numpy as np
if __package__:
    from . import single as s, carousel_limits as c
else:
    import single as s, carousel_limits as c


def response(w,cols,law,shift):
    sites=list(range(0,12,2))
    frozen=set()
    for d in w[:5]:
        proposals=[(site+(0 if j in frozen else cols[d][j]))%13 for j,site in enumerate(sites)]
        if law=='Dwell':
            frozen={j for j,a in enumerate(proposals) if j not in frozen and proposals.count(a)>1}
        sites=[old if law=='Yield' and proposals.count(z)>1 else z for old,z in zip(sites,proposals)]
    return (sum((site-w[-1])%13<4 for site in sites)+shift)%7


def check_history(data,offset):
    X,Y,decisions=(data[a] for a in ('x','y','events'))
    c.check(len(X)==len(Y)==len(decisions)==32)
    c.check(X[:2]==[[0]*6,[0]*5+[9]] and Y[:2]==[(offset+2)%7,(offset+1)%7])
    alive=np.ones((3,7,729),bool)
    keep=offset in (0,1)
    fixed=[[v]*6 for v in (0,1,-1,1,-1,1,-1,0)]
    def mass():
        counts=(7*c.COUNT if keep else 0)
        return [counts if offset==j else 0 for j in range(2)]+[
            prod(map(int,table.sum(1))) for table in alive]
    info={}
    for j,(w,y,e) in enumerate(zip(X,Y,decisions)):
        c.check(e['order']==j and e['prefix']==s.seal([X[:j],Y[:j],w]))
        if j<2:continue
        label,=set(w[:5])-{0}
        c.check(all(0<=a<=7 for a in w[:5]) and 0<=w[-1]<=12 and w not in X[:j])
        c.check(label==e['column'] and e['sizes']==alive.sum(2).tolist() and e['mass']==mass())
        m=mass()
        v=np.zeros(7)
        if keep:
            predicted=response(w,fixed,'Direct',offset)
            v[predicted]=sum(m[:2])
            keep=predicted==y
        for law,name in enumerate(c.RULES):
            pos,_=c.run(c.ALL,np.sign(w[:5]),name)
            z=(c.sensed(pos)[:,w[-1]]+offset)%7
            active=alive[law,label-1]
            if m[law+2]:
                v+=np.bincount(z[active],minlength=7)*(m[law+2]/active.sum())
            active&=(z==y)
        c.check(np.max(np.abs(v/v.sum()-np.array(e['display'])))<1.e-12)
        if j in (15,31):info[j+1]=mass()
    c.check(data['work']['final_mass']==mass() and data['work']['support']==s.seal(alive.tobytes()))
    return info


def run():
    summary=[]
    observed=[]
    for g in range(2):
        rng=Random(581302170+g)
        rows=[[0]*6]+[[rng.choice((-1,0,1)) for _ in range(6)] for _ in range(7)]
        for i,k in enumerate(s.NAMES):
            control=i<2
            if g and control:continue
            cols=[[v]*6 for v in (0,1,-1,1,-1,1,-1,0)] if control else rows
            shift=i if control else g+2
            start=time.process_time()
            trace=s.buyer(lambda w:response(w,cols,k,shift))
            observed.append(time.process_time()-start)
            summary.append(dict(sample=g,case=k,trace=s.seal(trace),weights=check_history(trace,shift)))
    print('Maximum buyer CPU seconds',max(observed),file=sys.stderr)
    return dict(order=s.NAMES,examples=summary)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
