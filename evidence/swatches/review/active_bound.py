"""Exact occupancy lower bound for the Active 16-order transcript alone."""
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
from math import factorial,comb
import json

V=tuple(i for i in range(128) if i.bit_count()%2==0)
L=tuple(i for i in V if i.bit_count()>2)
GROUPS=tuple(tuple(x for x in L if (x^3).bit_count()==2 and ((x^5).bit_count()==2)==b)
             for b in (True,False))+(tuple(x for x in L if (x^3).bit_count()!=2),)


def profile(r):
    return tuple((sum((x^r).bit_count()<=2 for x in u),sum((x^r).bit_count()>2 for x in u))
                 for u in GROUPS)


@lru_cache(None)
def orientation(k,q):
    # Uniform k positives among n. Choose the predicted set size before
    # seeing its overlap, then permit arbitrary orientation after seeing it.
    n=k+q
    def risk(l):
        s=0
        for j in range(max(0,l-q),min(k,l)+1):
            mistakes=k+l-2*j
            s+=min(mistakes,n-mistakes)*comb(k,j)*comb(q,l-j)
        return F(s,comb(n,l))
    return min(risk(l) for l in range(n//2+1))


@lru_cache(None)
def lowest(p,flip):
    # Counts of unseen coordinate subsets by size and forced loss.
    counts={(0,0):1}
    for a,b in p+((22,0),):
        updated=Counter()
        for i in range(a+1):
            for j in range(b+1):
                multiplicity=comb(a,i)*comb(b,j)
                cost=orientation(i,j) if flip else min(i,j)
                for (n,d),w in counts.items():
                    updated[n+i+j,d+cost]+=w*multiplicity
        counts=updated
    out=[]
    for k in range(65):
        left=comb(64,k)
        value=0
        if sum(w for (n,d),w in counts.items() if n==k)!=left:
            raise ArithmeticError('subsets')
        for d in sorted(d for n,d in counts if k==n):
            amount=min(left,64*counts[k,d])
            value+=d*amount
            left-=amount
            if not left:
                break
        out.append(F(value,comb(64,k)))
    return out


def error(flip):
    histogram=Counter(map(profile,V))
    lower=[sum(w*lowest(p,flip)[k] for p,w in histogram.items())/64 for k in range(65)]
    seen={1:F(1)}
    loss=F(0)
    for t in range(1,56):
        fresh=1-F(min(t,6),20)
        loss+=fresh*sum(w*lower[64-s] for s,w in seen.items())/64
        nxt=Counter()
        for s,w in seen.items():
            gain=fresh*(64-s)/64
            nxt[s+1]+=w*gain
            nxt[s]+=w*(1-gain)
        seen=nxt
    if sum(seen.values())!=1:
        raise ArithmeticError('count mass')
    return loss/56


def upper(q):
    d=10**12
    return ((q.numerator*d+q.denominator-1)//q.denominator)/d


def report():
    if tuple(map(len,GROUPS))!=(4,6,32):
        raise ArithmeticError('outer grouping')
    return dict(sizes=list(map(len,GROUPS)),completions=factorial(4)*factorial(6)*factorial(32),
                cases=len(set(map(profile,V))),initial_score_upper=upper(1-error(False)),
                arbitrary_flip_score_upper=upper(1-error(True)))


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
