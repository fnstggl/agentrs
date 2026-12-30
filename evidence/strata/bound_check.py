"""Verify the active collision argument by explicit difference distributions."""
import json
from collections import Counter,defaultdict
from functools import lru_cache
from math import gcd
from fractions import Fraction
from .report import read
from .compile import key
from . import model

TOTAL=192**48


@lru_cache(None)
def count(mode,types):
    prev={(0,0,0):1}
    for _ in range(48):
        updated=Counter()
        for (left,right,d),mult in prev.items():
            for (a,b),n in types:
                step=a*(1-mode*left)-b*(1-mode*right)
                updated[a,b,d+step]+=mult*n
        prev=updated
    assert sum(prev.values())==TOTAL
    return sum(v for (a,b,d),v in prev.items() if d==0)


def check_band(weights,hits,mode):
    # Every adaptive support in this pilot has only one sensor type.
    m=min(len(weights),25 if mode else 49)
    n=sum(weights)
    lower=Fraction(max(sum(t*w for w,t in zip(weights,row)) for row in hits),TOTAL*n)
    if max(weights)*2>=n:
        return lower,lower
    g=gcd(*weights)
    n//=g
    w=[x//g for x in weights]
    collision=Fraction(sum(a*b*t for a,row in zip(w,hits) for b,t in zip(w,row)),TOTAL)
    # Explicitly balance the remaining votes. Bound the expected
    # winning vote by *every* affine support of the convex lower hull.
    hull=[]
    for k in range((n+m-1)//m,n+1):
        counts=[0]*(m-1)
        for j in range(n-k):
            counts[j%(m-1)]+=1
        hull.append((k,k*k+sum(v*v for v in counts)))
    lines=[Fraction(k)+(collision-a)/(b-a) for (k,a),(_,b) in zip(hull,hull[1:])]
    upper=min(lines)/n
    assert lower<=upper<=1
    return lower,upper


def check():
    out=[]
    for h in range(8):
        for r in read(h)[:2]:
            path=r['paths']['active']
            result=path['exact']['fits']['16']['stats']
            assert result['complete']
            specs=result['witnesses']
            weights=result['weights']
            (mode,)=set(g[2] for g in specs)
            patterns=model.field([g[:2] for g in specs])[:,:192].astype(int).tolist()
            hits=[[count(mode,tuple(sorted(Counter(zip(a,b)).items()))) for b in patterns] for a in patterns]
            initial=check_band(weights,hits,mode)
            # Regroup by future questions, with every possible reply.
            later=[q for q,y in path['paid'][16:]]
            groups=defaultdict(list)
            for i,y in enumerate(model.predict(specs,later)):
                groups[tuple(y)].append(i)
            final=[Fraction(0),Fraction(0)]
            for idx in groups.values():
                masses=[weights[j] for j in idx]
                bounds=check_band(masses,[[hits[i][j] for j in idx] for i in idx],mode)
                for j in (0,1):
                    final[j]+=bounds[j]*sum(masses)/sum(weights)
            out.append([*initial,*final,max(0,final[0]-initial[1]),final[1]-initial[0]])
    means=[sum(col)/len(out) for col in zip(*out)]
    print([float(x) for x in means])
    return out,means


if __name__=='__main__':
    check()
