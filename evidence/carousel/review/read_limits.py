"""Finite witnesses and bounds independent of the development draws."""
from collections import Counter
from fractions import Fraction
from itertools import combinations,product
from math import comb
import json
import numpy as np
if __package__:
    from .read_motion import (INITIAL,artifact,exercise,machine,require,step,trajectory)
else:
    from read_motion import INITIAL,artifact,exercise,machine,require,step,trajectory

ALL=tuple(product((-1,0,1),repeat=6))
IDLE=(0,)*6
ROOT=(INITIAL,IDLE)


def histogram(pos):
    return tuple(pos.count(j) for j in range(13))


def windows(pos):
    h=histogram(tuple(pos))
    return tuple(sum((h+h)[j:j+4]) for j in range(13))


def invert(c):
    a=[0]*13
    for i in range(12):
        p=(4*i)%13
        a[(p+4)%13]=a[p]+c[(p+1)%13]-c[p]
    delta,rem=divmod(6-sum(a),13)
    require(not rem)
    return tuple(v+delta for v in a)


def sensitivity():
    all_counts=[]
    for change in ALL:
        pos=step(ROOT,change,0)[0]
        view=windows(pos)
        require(invert(view)==histogram(pos))
        all_counts.append(view)
    c=np.asarray(all_counts)
    require(len(np.unique(c,axis=0))==729)
    # If every 11-site design collides, all smaller designs do too.
    for subset in combinations(range(13),11):
        require(len(np.unique(c[:,subset]@(8**np.arange(11))))<729)
    require(len(np.unique(c[:,:12]@(8**np.arange(12))))==729)
    return dict(one_pulse_signatures=len(c),minimum_fixed_sites=12,
                exact_16_upper=7**14/3**42)


def contact(columns,horizon):
    # Simultaneous first contact occurs exactly when a free pair can reach separation zero.
    for i,j in combinations(range(6),2):
        delta={row[j]-row[i] for row in columns}
        points={INITIAL[j]-INITIAL[i]}
        for _ in range(horizon):
            points={(p+d)%13 for d in delta for p in points}
            if 0 in points:
                return True
    return False


def separated(columns,horizon):
    # A full vector difference has some legal scalar sensor separating it.
    for h in range(2,horizon+1):
        for seq in product(columns,repeat=h):
            a=b=ROOT
            for command in seq:
                a=step(a,command,0)
                b=step(b,command,2)
            if sorted(a[0])!=sorted(b[0]):
                return True
    return False


def count(h):
    # Negative differences would cause an adjacent collision in at most two steps.
    alphabet=[x for x in ALL if not contact((x,),h)]
    require(all(sorted(x)==list(x) for x in alphabet))
    if h==4:
        for x in set(ALL)-set(alphabet):
            require(separated([x],5))
    nonconstant=[x for x in alphabet if len(set(x))>1]
    invalid=set()
    for i,j in combinations(range(len(nonconstant)),2):
        letters=(nonconstant[i],nonconstant[j])
        if contact(letters,h):
            invalid.add((i,j))
            if h==4:
                require(separated(letters,5))
    bins=[]
    total=0
    for n in range(8):
        subsets=sum(not any(pair in invalid for pair in combinations(indices,2))
                    for indices in combinations(range(len(nonconstant)),n))
        ways=sum((-1)**j*comb(n,j)*(n+3-j)**7 for j in range(n+1))
        bins.append(subsets)
        total+=ways*subsets
    return dict(single=len(alphabet),cliques=bins,tables=total,total=3**42)


def alias():
    # The same nonzero increment for every nonzero command in the published stress fixture.
    delta=(-1,-1,-1,1,1,1)
    rows=[[v]*7 for v in delta]
    states=[ROOT]*3
    events=[]
    for t in range(1,10):
        states=[step(s,delta,k) for k,s in enumerate(states)]
        f=np.asarray([windows(s[0]) for s in states])
        if t<8:
            require((f==f[0]).all())
        else:
            j=int(np.argmax((f[1:]!=f[0]).any(0)))
            events.append([t,j,f[:,j].tolist()])
            for k in range(3):
                spec=[k,rows]
                vm=machine(artifact(spec))
                require(exercise(vm,spec,[[1]*t+[j]])[0]==f[k,j])
        if t==8:
            require((f[0]==f[2]).all() and (f[0]!=f[1]).sum()==4)
        if t==9:
            require((f[0]!=f[2]).any())
    # Include idle ticks explicitly, since a Dwell release can occur on an idle tick.
    paths=Counter({(ROOT,ROOT,ROOT):1})
    risk={}
    for t in range(1,12):
        nxt=Counter()
        for group,mult in paths.items():
            for direction,weight in ((IDLE,1),(delta,7)):
                outcome=tuple(step(s,direction,k) for k,s in enumerate(group))
                nxt[outcome]+=mult*weight
        paths=nxt
        if t in (8,11):
            hits=0
            for profile,mult in paths.items():
                frontier=zip(*(windows(row[0]) for row in profile))
                hits+=mult*sum(max(Counter(z).values()) for z in frontier)
            risk[t]=Fraction(hits,8**t*13*3)
    return dict(separators=events,per_length={k:float(a) for k,a in risk.items()},
                mean=float(sum(risk.values())/2),rational=str(sum(risk.values())/2))


def causal():
    words=[[0,0,0,1,1,p] for p in range(13)]+[[0,0,1,0,1,p] for p in range(13)]
    out=[]
    for k in range(3):
        spec=[k,[[v]+[0]*6 for v in (1,-1,0,0,0,0)]]
        vm=machine(artifact(spec))
        z=exercise(vm,spec,words).reshape(2,13)
        require(z[:,0].tolist()==[2,2] and z[:,1].tolist()==([3,2] if k==2 else [2,2]))
        if k==2:
            trace,states=trajectory(spec,words)
            require(np.array_equal(states[0,3,:6],states[13,3,:6]))
            require(not np.array_equal(states[0,3,6:],states[13,3,6:]))
        out.append(z[:,:2].tolist())
    return out


if __name__=='__main__':
    result=dict(sensor=sensitivity(),through4=count(4),through5=count(5),
                conditional=alias(),causal=causal())
    print(json.dumps(result,sort_keys=True,indent=2))
