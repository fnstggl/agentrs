"""Certify comparison-plane counting, adaptive encodings and continuity bounds."""
from itertools import combinations,combinations_with_replacement,product
from math import comb,factorial,log2
from pathlib import Path
import json
import sys
import numpy as np
try:
    from . import allocation_check as v
except ImportError:
    import allocation_check as v

check=v.check
FREE=tuple(x for x in range(1,64) if x.bit_count()>1)
ANCHOR=(1,1,2,4,8,16,32,64)


def fills(weights):
    # Direct finite ± sums for independent spot checks of packed subset shifts.
    sums={0}
    for w in weights:
        sums={t+a for t in sums for a in (w,-w)}
    return 0 in sums and all(any(t in sums for t in range(2*p,128,4*p)) for p in ANCHOR[1:-1])


def count_summary(path):
    lines=[tuple(int(q) for q in line.split()) for line in path.read_text().splitlines()]
    check([x for x,m,n in lines]==list(FREE[:-7]),'subtrees')
    for i,(x,m,n) in enumerate(lines):
        check(m==comb(len(FREE)-i-1,7) and 0<=n<=m,'subtree size')
        if m<=15000:
            exact=sum(fills((x,)+suffix) for suffix in combinations(FREE[i+1:],7))
            check(exact==n,'direct signed sums')
    check(sum(m for _,m,n in lines)==comb(57,8),'cardinality')
    valid=sum(n for x,m,n in lines)
    check(valid==443809100,'certificate count')
    number=valid*factorial(16)*2**15
    return dict(certified=valid,planes=number,bits=log2(number),subtrees=v.sha(lines),
                max_exact={n:2*7**(n-2)/number for n in (16,32)})


def witness():
    # Confirm one complete plane's tie space by a minor of nonzero modular rank.
    residual=next(z for z in combinations(FREE,8) if fills(z))
    weights=ANCHOR+residual
    zero=[]
    for s in product((-1,1),repeat=16):
        if not sum(t*x for t,x in zip(s,weights,strict=True)):
            zero.append(s)
    rows=np.asarray(zero,dtype=np.int64)
    # Use exact arithmetic over a small prime. The true null vector supplies
    # an independent upper bound of fifteen on rational rank.
    rank=0
    for col in range(16):
        available=np.flatnonzero(rows[rank:,col]%101)
        if not len(available):
            continue
        i=rank+int(available[0])
        rows[[rank,i]]=rows[[i,rank]]
        rows[rank]=rows[rank]*pow(int(rows[rank,col]),-1,101)%101
        rows[rank+1:]=(rows[rank+1:]-rows[rank+1:,col,None]*rows[rank])%101
        rank+=1
    check(rank==15,'tie rank')
    return dict(weights=weights,zeroes=len(zero),rank=rank)


def decode(bits):
    a,b,c,d,e=bits
    first=b+c+d+3*e
    if first in (0,6):
        second=a
    elif first==3:
        second=a+2*e
    else:
        second=3*a+c+2*d
    return first,second


def encodings():
    outcomes={decode(w) for w in product((0,1),repeat=5)}
    check(len(outcomes)==32 and all(max(y)<=6 for y in outcomes),'two readings')
    # Check if any nonnegative integer multiset totaling at most six
    # could leave all eight-bit first-step buckets of size <=49.
    plans=[]
    for choice in combinations_with_replacement(range(9),6):
        slots=tuple(choice.count(i) for i in range(8))
        if slots!=tuple(sorted(slots)):
            continue
        h=np.array([1]+[0]*6)
        for t in slots:
            h+=np.r_[np.zeros(t,int),h[:7-t]]
        if max(h)<=49:
            plans.append((slots,h.tolist()))
    check(plans==[((0,0,0,0,1,1,1,3),[16,48,48,32,48,48,16])],'first multiset')
    # A size-48 branch has four free bits, three one-hot bits, one known zero.
    branch=np.array([(*u,int(j==0),int(j==1),int(j==2),0)
                     for u in product(range(2),repeat=4) for j in range(3)])
    minimum=48
    for choice in combinations_with_replacement(range(9),6):
        taps=np.array([choice.count(i) for i in range(8)])
        minimum=min(minimum,int(max(np.bincount(branch@taps))))
    check(minimum>7,'eight-bit obstruction')
    return dict(five_bits=len(outcomes),first=plans[0],smallest_worst_second=minimum)


def bounds(truth,estimate,n,m):
    # Random requests and slots, uniform with replacement.
    yes=(truth&estimate).mean(1)
    no=(~truth&~estimate).mean(1)
    row=(truth!=estimate).mean(1)
    col=(truth!=estimate).mean(0)
    prob=np.ones((n+1,m+1))
    for i in range(1,n+1):
        for j in range(1,m+1):
            prob[i,j]=np.mean(no**j+sum(no**d*yes*prob[i-1,j-1-d] for d in range(j)))
    flex=1-min(1.,n*np.mean(1-(1-row)**m),m*np.mean(1-(1-col)**n))
    return float(prob[n,m]),float(flex)


def stability():
    original=[[64,48,34,-26,17,-58,29,-19],[-62,44,-16,27,11,-11,18,52]]
    target=v.eligibility(original)
    out=[]
    for amount in (1,2,4,8):
        estimate=[original[0].copy(),original[1].copy()]
        estimate[0][0]-=amount
        approx=v.eligibility(estimate)
        mean=np.mean([bounds(target,approx,n,m) for n,m in product((7,8),range(7,13))],0)
        out.append([amount,int((approx!=target).sum()),*[round(float(u),8) for u in mean]])
    return out


def results(path):
    return dict(space=count_summary(path),example=witness(),codes=encodings(),bounds=stability())


if __name__=='__main__':
    print(json.dumps(results(Path(sys.argv[1])),sort_keys=True,indent=2))
