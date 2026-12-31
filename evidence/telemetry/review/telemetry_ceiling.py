"""Retrospective two-output quality ceiling on matched histories and goals."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
if __package__:
    from . import telemetry_orders as orders
else:
    import telemetry_orders as orders
s=orders.s


def price_ceiling(a,b):
    counts=Counter(u+v for u,v in zip(a,b,strict=True))
    n=len(a)
    lower,center,upper=sorted(counts)
    s.require(upper-center==center-lower,'midpoints')
    low,mid,high=(counts[q] for q in (lower,center,upper))
    t=Fraction(center-lower,200)
    constant=Fraction(sum((u-v)**2 for u,v in zip(a,b)),40000*n)
    s.require(constant==t**2*mid/n,'paired scatter')
    penalty=t**2*mid/n*min(Fraction(low,low+mid),Fraction(high,high+mid))
    arbitrary=1-constant
    binary=arbitrary-penalty
    # Independently exhaust all assignments of the midpoint classes.
    best=Fraction()
    for mask in product((0,1),repeat=3):
        loss=0
        for bucket in (0,1):
            vals=[m for m,i in zip(sorted(counts),mask) if i==bucket]
            if vals:
                avg=Fraction(sum(counts[m]*m for m in vals),sum(counts[m] for m in vals))
                loss+=sum(counts[m]*(avg-m)**2 for m in vals)
        best=max(best,arbitrary-loss/(40000*n))
    s.require(binary==best,'binary partition')
    return [low,mid,high],arbitrary,binary


def audit(folder):
    data=s.read(folder,'tapes-cover')
    goals=s.read(folder,'goals')
    groups=[]
    prices=[]
    for g in s.GROUPS:
        k,l=(g,'Adjacent'),(g,'Posted')
        x,y=orders.verify(data[k])
        s.require((x,y)==orders.verify(data[l]) and x==orders.fixed('cover'),'paired histories')
        words=s.goals(g)
        for j in (k,l):
            s.require(words==goals[j]['x'] and s.instance(*j).prices(words)==goals[j]['p'],'paired goals')
        counts,arb,binary=price_ceiling(*(s.flatten(goals[j]['p']) for j in (k,l)))
        groups.append(dict(g=g,counts=counts,free=str(arb),binary=str(binary)))
        prices.append((arb,binary))
    return dict(tapes=s.sha(list(data.values())),goals=s.sha(list(goals.values())),
            groups=groups,means=[float(sum(u)/len(u)) for u in zip(*prices)],
            below_threshold=sum(b<Fraction(97,100) for _,b in prices))


if __name__=='__main__':
    print(s.canonical(audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path('telemetry'))).decode())
