"""Exact finite-goal twin ceilings and independent population bounds."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
import numpy as np

if __package__:
    from . import reader as r
else:
    import reader as r

f = r.f
GROUPS = range(20,28)
KINDS = ('snap','slide')


def devices(group,kind):
    a = r.device(380+group,kind)
    complement = 7 if kind=='snap' else 11
    b = [(f.BASIS.index((c,x,complement-y)),w) for i,w in a[0] for c,x,y in [f.BASIS[i]]]
    return a,(b,0)


def schedule(early):
    up = [(i,1) for i in range(4,23,2)]+[(12,2),(16,2),(20,2),(24,3)]
    down = [(i,1) for i in range(1,22,2)]+[(0,2),(4,2),(8,2),(12,2),(16,3)]
    virgin = [r.ZERO[:5]+[list(t)] for t in up]
    release = [r.FULL[1:]+[list(t)] for t in down]
    if early:
        order = [release[i] for i in (*range(0,16,2),*range(1,16,2))]
        return [r.ZERO,r.FULL]+[x for pair in zip(virgin,order) for x in pair]+order[14:]
    return [r.ZERO,r.FULL]+virgin+release


def snap(laws):
    # Exact distribution of the 16 switches after each command.
    elements = laws[0][0]+laws[1][0]
    ops = Counter()
    for x,p in f.COMMANDS:
        on,retain = 0,0
        for j,(idx,w) in enumerate(elements):
            c,a,b = f.BASIS[idx]
            if x>=c+p*a:
                on |= 1<<j
            elif x>c-p*b:
                retain |= 1<<j
        ops[on,retain] += 1
    weight = [w for _,w in laws[0][0]]
    meter = [round(1000*sum(v for i,v in enumerate(weight) if m>>i&1)/sum(weight)) for m in range(256)]
    mass = {0:1}
    ratios = []
    for n in range(1,15):
        later = Counter()
        for state,count in mass.items():
            for (on,retain),ways in ops.items():
                later[on|(state&retain)] += count*ways
        mass = later
        if n in (10,14):
            f.check(sum(mass.values())==75**n,'population mass')
            count = sum(v for z,v in mass.items() if abs(meter[z&255]-meter[z>>8])>40)
            ratios.append(Fraction(count,75**n))
    return sum(ratios)/2


def slide(laws):
    # Exhaust all possible final three commands, enclosing every preceding
    # trajectory between its reset and maximal loading bounds.
    ids = [idx for law in laws for idx,_ in law[0]]
    _,a,b = np.array(f.BASIS,dtype=np.int32)[ids].T
    w = np.array([v for _,v in laws[0][0]],dtype=np.int64)
    scale = int((24-a[:8])@w)
    # Same lower clamp and ordered upper clamps preserve the ordering.
    # The pairwise spread grows at most to 3 times the gap in unloading slack.
    min_gap = np.minimum(0,3*(b[:8]-b[8:]))
    max_gap = np.maximum(0,3*(b[:8]-b[8:]))
    end = np.array(list(product(f.COMMANDS,repeat=2)),dtype=np.int32)
    def meter(x):
        return np.rint(1000*(x@w)/scale).astype(np.int64)
    conflicts = 0
    for x,p in f.COMMANDS:
        low,high = np.maximum(x-p*a,0),np.minimum(24-a,x+p*b)
        for xx,pp in end.transpose(1,2,0):
            bottom = xx[:,None]-pp[:,None]*a
            top = xx[:,None]+pp[:,None]*b
            low = np.clip(low,bottom,top)
            high = np.clip(high,bottom,top)
        left = np.maximum(low[:,:8]-high[:,8:],min_gap)@w
        right = np.minimum(high[:,:8]-low[:,8:],max_gap)@w
        # >41 before rounding is sufficient. Integer endpoint readings
        # can sometimes certify a contradiction even below that threshold.
        conflict = (1000*left>41*scale)|(1000*right < -41*scale)
        conflict |= (meter(low[:,:8])-meter(high[:,8:])>40)|(meter(low[:,8:])-meter(high[:,:8])>40)
        conflicts += int(conflict.sum())
    return Fraction(conflicts,75**3)


def held(group):
    tests = r.goals(9400+group)
    return np.vstack([f.values(tests[:64]),f.values(tests[64:])])


def pair(group,kind):
    laws = devices(group,kind)
    a,b = [r.readings(law,held(group)) for law in laws]
    gaps = np.abs(a-b)
    d = int((gaps>40).sum())
    j = int(gaps.argmax())
    test = r.goals(9400+group)[j]
    row = dict(conflicts=d,goal=[j,int(a[j]),int(b[j]),test])
    risk = (snap if kind=='snap' else slide)(laws)
    row['population_conflict_lower'] = [risk.numerator,risk.denominator]
    f.check(sorted(schedule(False))==sorted(schedule(True)),'pairing')
    for label,early in [('late',False),('early',True)]:
        words = schedule(early)
        steps = f.values(words)
        y,z = [r.readings(law,steps) for law in laws]
        first = next((i for i,(u,v) in enumerate(zip(y,z),1) if u!=v),None)
        if not early:
            f.check(not first or first>16,'virgin')
        hidden = first is None or first>16
        row[label] = dict(first=first,replies=[int(y[first-1]),int(z[first-1])] if first else None,
                  word=words[first-1] if first else None,
                  sum_ceiling16=(256-d if hidden else 256),
                  worst_twin16=(128-(d+1)//2 if hidden else 128),
                  sum_ceiling32=(256-d if first is None else 256),
                  population_ceiling16=float(1-risk/2 if hidden else 1))
    return row


def verify():
    return {f'{h}_{k}':pair(h,k) for h,k in product(GROUPS,KINDS)}


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
