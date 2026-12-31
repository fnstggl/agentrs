"""Constructive sixteen-read recovery with zero noise and exact testing limits."""
from fractions import Fraction
from itertools import permutations,product
from math import erfc,sqrt
import json


def frequency():
    ratios={}
    for d in range(37,42):
        for m in range(20,35):
            r=Fraction(m,d)
            if r in ratios:
                raise ValueError('ratio collision')
            ratios[r]=d
    return ratios


def wet(line):
    return [i*18+17 for i in line]


def unique(port):
    """Assumes the hypothetical noiseless mean service, never used in flood.run."""
    bought=[]
    def ask(w):
        if len(bought)>=16:
            raise ValueError('budget')
        bought.append(w[:])
        return port(w)
    opening=ask([4])
    ask([22])
    solo=[ask(wet([i]*6)) for i in range(8)]
    if max(solo)==min(solo):
        if opening==0:
            return ('Local',[],[],solo[0]/39),bought
        return (('Keep' if opening>0 else 'Flip'),[],[],opening/2),bought
    order=sorted(range(8),key=lambda i:abs(solo[i]))
    sources,sinks=order[:4],order[4:]
    ratio=abs(solo[sources[0]]/solo[sinks[0]])
    options=[v for r,v in frequency().items() if abs(float(r)-ratio)<1e-10]
    (denominator,)=options
    scale=solo[sinks[0]]/denominator
    m=[round(y/scale) for y in solo]
    c=[0]*8
    for i in sinks:
        c[i]=43-m[i]
    (lag,)=[lag for lag in (0,1) if 8<=sum(38-6*lag-m[i] for i in sources)-sum(c)<=24]
    pairs=[]
    for i in sources:
        total=38-6*lag-m[i]
        for j in sinks[:-1]:
            seen=round(ask(wet([i,j]*3))/scale)
            if seen==39+lag-total:
                break
            if seen!=36-total-c[j]:
                raise ValueError('not a mean measurement')
        else:
            j=sinks[-1]
        pairs.append([i,j])
        c[i]=total-c[j]
        sinks.remove(j)
    return (('Transit' if lag else 'Direct'),c,sorted(pairs),scale),bought


def powers():
    # Maximal difference in cumulative count across all exogenous inflows to a 5/6 sink.
    # Inputs larger than 6 force both states full, with the same difference as 6.
    states={(0,0,0)}
    rows=[]
    for n in range(1,7):
        next_set=set()
        for a,b,difference in states:
            for v,d in product(range(7),range(2)):
                i=max(a-d,0)+v
                j=max(b-d,0)+v
                delta=max(i-5,0)-max(j-6,0)
                next_set.add((min(i,5),min(j,6),difference+delta))
        states=next_set
        if {diff for _,_,diff in states}!={0,1}:
            raise ValueError('sensitivity')
        rows.append(len(states))
    return rows


def proof():
    from runoff import host
    # Exhaustive local arithmetic covers every possible third sink and unused link.
    checked=0
    for lag,(a,b,c) in product((0,1),product(range(2,7),repeat=3)):
        s=(('Transit' if lag else 'Direct'),[a,b,2,c,2,2,2,2],[[0,1],[2,3],[4,5],[6,7]],1.)
        for word,m in (([0]*6,38-6*lag-a-b),([1]*6,43-b),
                       ([0,1]*3,39+lag-a-b),([0,3]*3,36-a-b-c)):
            if host.detail(s,wet(word))[1]!=m:
                raise ValueError('flood identity')
            checked+=1
    worst=0
    graphs=0
    for lag,sites in product((0,1),permutations(range(8))):
        if tuple(sorted(sites[::2]))!=sites[::2]:
            continue
        kind=('Direct','Transit')[lag]
        pairs=[list(sites[i:i+2]) for i in range(0,8,2)]
        s=(kind,[4]*8,pairs,-.87)
        got,tape=unique(lambda w:host.detail(s,w)[1])
        if got[:3]!=s[:3] or abs(got[3]-s[3])>1.e-10:
            raise ValueError('links')
        worst=max(worst,len(tape))
        graphs+=1
    return dict(ratios=len(frequency()),identities=checked,graphs=graphs,maximum=worst,
                sensitivity_states=powers(),
                minimum_error={str(g):{str(n):.5*erfc(g*sqrt(n-2)/(2*1.25*sqrt(2)))
                                      for n in (16,32)} for g in (.85,1.,1.15)})


if __name__=='__main__':
    print(json.dumps(proof(),separators=(',',':'),sort_keys=True))
