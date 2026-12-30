"""Conventional rival on paid switch responses. No host or judge imports.

Branch on one signature, partitioning completions by its integer mass.
Scales are visited in increasing order with one global tree budget.
On truncation the returned profiles are an ordered partial set.
"""
from functools import lru_cache
import math
import numpy as np


def scale_test(y,first,last):
    # At a fixed denominator, if any numerator rounds to y, one nearest
    # to the bin center does. Compute ties explicitly with division.
    d = np.arange(first,last+1)[:,None]
    numerator = (d*y+500)//1000
    lower,rem = np.divmod(1000*numerator,d)
    meter = lower+((2*rem>d)|((2*rem==d)&(lower%2==1)))
    good = (meter==y).all(1)
    return dict(zip(d[good,0].tolist(),numerator[good].tolist()))


def blocks(data):
    groups = {}
    for i,v in enumerate(data.T):
        groups.setdefault(tuple(v.tolist()),[]).append(i)
    return np.array(list(groups),dtype=int).T,list(groups.values())


@lru_cache(None)
def ways(size,q):
    # Dynamic programming over labeled members. Powers of x count
    # total mass. A factor C(size,m) selects m separate components.
    result = [0]
    counts = [1]+[0]*q
    for m in range(1,min(size,8)+1):
        counts = [sum(counts[max(0,t-8):t]) for t in range(q+1)]
        result.append(math.comb(size,m)*counts[-1])
    return tuple(result)


def count(groups,choices):
    coeff = [1]
    for j,q in choices:
        local = ways(len(groups[j]),q)
        out = [0]*9
        for a,m in enumerate(coeff):
            for b,n in enumerate(local[:9-a]):
                out[a+b] += m*n
        coeff = out
    return coeff[8]


class StopSearch(Exception):
    """The next attempted visit would exceed the declared node limit."""


def enumerate_profiles(data,y,budget=9000,targets=None,profile_limit=None):
    # Independent binary partition on one signature at a time. Each
    # branch sets its mass to zero or to one of the possible totals.
    matrix,groups = blocks(data)
    masks = [sum(1<<int(i) for i in np.flatnonzero(col)) for col in matrix]
    whole = (1<<len(groups))-1
    total,calls,results = 0,0,[]
    def search(unused,remaining,eq,chosen,slots):
        nonlocal calls,total
        if calls>=budget:
            raise StopSearch
        calls += 1
        if min(slots,remaining)<0 or 8*slots<remaining:
            return
        if not remaining:
            if not any(v for m,v in eq):
                n = count(groups,chosen)
                if n:
                    if profile_limit is not None and len(results)>=profile_limit:
                        raise StopSearch
                    total += n
                    results.append((sum(v for _,v in chosen),tuple(sorted(chosen)),n))
            return
        if slots==0:
            return
        # Complement bounds immediately discard impossible signatures.
        for m,v in eq:
            if v<0 or v>remaining:
                return
            if v==0:
                unused &= ~m
            if v==remaining:
                unused &= m
        if not unused:
            return
        rhs = {unused:remaining}
        for m,v in eq:
            if v>0:
                key = m&unused
                if not key or rhs.get(key,v)!=v:
                    return
                rhs[key] = v
        rows = sorted(rhs.items(),key=lambda x:(x[0].bit_count(),x[1]))
        best = rows[0]
        width = best[0].bit_count()
        occupied = 0
        bound = 0
        for i,(m,v) in enumerate(rows):
            if not occupied&m:
                bound += (v+7)//8
                if bound>slots:
                    return
                occupied |= m
            if width>1:
                for other,goal in rows[i+1:]:
                    if other&m!=m:
                        continue
                    if goal<v:
                        return
                    narrower = other^m
                    if goal==v:
                        search(unused&~narrower,remaining,rows,chosen,slots)
                        return
                    if narrower.bit_count()<width:
                        best,width = (narrower,goal-v),narrower.bit_count()
        m,v = best
        j = m.bit_length()-1
        flag = 1<<j
        if width==1:
            options = (v,) if v<=8*len(groups[j]) else ()
        else:
            limit = min([v,8*len(groups[j])]+[b for a,b in rows if flag&a])
            options = range(limit+1)
        for q in options:
            after = [(a,b-q if a&flag else b) for a,b in rows] if q else rows
            search(unused^flag,remaining-q,after,chosen+[(j,q)] if q else chosen,slots-(q+7)//8)
    if targets is None:
        targets = scale_test(y,8,64)
    try:
        for d,answers in targets.items():
            equations = [(whole,d)]
            for row,v in zip(masks,answers):
                equations += [(row,v),(whole^row,d-v)]
            search(whole,d,equations,[],8)
    except StopSearch:
        return None,calls,results,groups
    return total,calls,results,groups



def snap_search(matrix,y,stats):
    """Drop-in for inverse.snap_search. The caller prices 57 scale rows and
    one row per visited node, each times the length of the paid prefix.
    """
    if matrix.shape!=(len(y),468) or not 2<=len(y)<=32:
        raise ValueError('expected paid rows and 468 switch columns')
    targets = scale_test(y,8,64)
    total,calls,profiles,groups = enumerate_profiles(matrix,y,targets=targets)
    stats.update(snap_signatures=len(groups),snap_scales=len(targets),
                 branches=calls,capped=total is None,profiles=len(profiles),
                 worlds=sum(item[2] for item in profiles))
    return profiles,groups
