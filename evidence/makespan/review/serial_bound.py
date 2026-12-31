"""Independent finite limits for schedule identification, with no pilot data."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations,combinations_with_replacement,permutations
from math import comb,factorial
import json


def check(flag):
    if not flag:
        raise ValueError('certificate')


def timing(edges,line,directed=False):
    # Longest path over the ordered operations, using only earlier conflicts.
    work=[]
    for token in line:
        j,u=divmod(token,8)
        a,b=edges[j]
        operations=[(1<<a,u+1),(1<<b,u+1)] if directed else [((1<<a)|(1<<b),2*(u+1))]
        within=0
        for mask,duration in operations:
            prior=max((end for used,end in work if mask&used),default=0)
            within=max(within,prior)+duration
            work.append((mask,within))
    return max((end for _,end in work),default=0)


def cover():
    paths=[]
    for j in range(12):
        walk=[(j+(i//2 if i%2==0 else -(i+1)//2))%24 for i in range(24)]
        paths.append(walk)
    lines=[p[b:b+10] for p in paths for b in (0,9)]
    last=[]
    for residue in range(3):
        row=[]
        for p in paths[residue::3]:
            check(not row or p[18]==row[-1])
            row.extend(p[19:] if row else p[18:])
        lines.extend([row[:10],row[9:19]])
        last.extend(row[18:])
    lines.append(last)
    check(len(lines)==31 and max(map(len,lines))==10)
    pairs={tuple(sorted((i,j))) for row in lines for i,j in zip(row,row[1:])}
    check(set(combinations(range(24),2))<=pairs)
    return [[8*j for j in row] for row in lines]


def star_bound(d):
    # Avoid both A -> B and B -> A adjacencies, for a singleton A and d members of B.
    x,y,z=1,d,23-d
    equality=F(0)
    for n in range(2,21):
        x,y,z=x+z,d*(y+z),(23-d)*(x+y+z)
        if n>=14:
            equality+=F(x+y+z,7*24**n)
    return dict(missing=d,equal=float(equality),worst_mean_hits=float(64*(1+equality)))


def terminal_sets(repetitions):
    best=0
    tested=0
    for n in range(1,11):
        for d in combinations_with_replacement(range(1,9),n):
            tested+=1
            subtotal=1
            for t in d:
                for _ in range(repetitions):
                    subtotal|=subtotal<<t
            low=max(repetitions*max(d),(sum(d)+3)//4)
            count=(subtotal>>low).bit_count()
            if count>best:
                best=count
                witness=d
    return dict(bound=best,relaxation_maximizer=list(witness),multisets=tested)


@lru_cache(None)
def capped_graphs(caps):
    # Counts by number of present edges on distinct vertices with residual capacities.
    # Order the remaining capacities for memoization. Choices retain their multiplicities.
    if not caps:
        return Counter({0:1})
    result=Counter()
    pool=[j for j,t in enumerate(caps[:-1]) if t]
    for m in range(min(caps[-1],len(pool))+1):
        for choice in combinations(pool,m):
            new=tuple(sorted(t-(j in choice) for j,t in enumerate(caps[:-1])))
            for k,c in capped_graphs(new).items():
                result[k+m]+=c
    return result


def onto(m,n):
    return sum((-1)**i*comb(m,i)*(m-i)**n for i in range(m+1))


def bounds():
    c=terminal_sets(1)
    h=terminal_sets(2)
    bad_split=0
    for j in range(2,5):
        s,t=comb(j,2),comb(8-j,2)
        ways=comb(8,j)//(2 if j==4 else 1)
        bad_split+=ways*((s+t)**24-s**24-t**24)
    low=sum(n*onto(m,24) for m,n in capped_graphs((3,)*8).items())
    twin=8*comb(7,2)*(18**24-2*17**24+16**24)
    c.update(split=bad_split,degree=low,twins=twin,
             upper16=(bad_split+low+twin+c['bound']**14*factorial(8))/28**24)
    h.update(upper16=h['bound']**14*factorial(8)/56**24)
    return dict(Coupled=c,Handoff=h)


def signatures():
    count=[]
    for temporal in (False,True):
        for long in (False,True):
            mapping={}
            for first in permutations(range(4),2):
                for second in permutations(range(4),2):
                    pair=(first,second)
                    key=tuple(a==b for a in first for b in second)
                    if not temporal:
                        key=any(key)
                    sig=[]
                    for i in range(2):
                        for a,b in ((8,8),(4,8),(8,4)) if long else ((1,1),(1,2),(2,1)):
                            w=([8*i]*12 if long else [])+[8*i+a-1,8*(1-i)+b-1]
                            sig.append(timing(pair,w,temporal))
                    check(mapping.setdefault(key,tuple(sig))==tuple(sig))
            check(len(mapping)==len(set(mapping.values()))==(7 if temporal else 2))
            count.append(len(mapping))
    return count


def run():
    orders=cover()
    return dict(limits=bounds(),paired_signatures=signatures(),
                fresh_for_serial=len(orders),serial_cover_actions=5+sum(len(w)+2 for w in orders),
                restricted=[star_bound(23-2*9*(n-2)//24) for n in (16,32)])


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
