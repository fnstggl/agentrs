"""Exact background mismatch rates for alias controllers sharing a stream."""
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
from itertools import permutations
from math import comb
import json

SITES=range(4)
PAIRS=list(permutations(SITES,2))
D=2*12*4096
KINDS=('Subscribe','Share')


def majority(n):
    failures=sum(comb(n,i)*15**(n-i) for i in range(n//2+1,n+1))
    ties=comb(n,n//2)*15**(n//2) if not n%2 else 0
    return F(2*failures+ties,2*16**n)


def start(law):
    return tuple(1<<i for i in SITES) if law=='Share' else (-1,)*4


@lru_cache(None)
def copy(law,s,i,j,event):
    sy=list(s)
    if law=='Subscribe':
        sy[i]=j if event else -1
    else:
        sy=[a&~(1<<i) for a in s]
        joined=(sy[j] if event else 0)|(1<<i)
        for t in SITES:
            if joined>>t&1:
                sy[t]=joined
    return tuple(sy)


@lru_cache(None)
def put(law,s,i):
    if law=='Share':
        return s,s[i]
    out=list(s)
    out[i]=-1
    affected=(1<<i)+sum(1<<r for r,v in enumerate(s) if v==i)
    return tuple(out),affected


def context(k,force=False):
    """Known k exact clauses. The optional alternative always attaches."""
    neither=7**4
    missed=7**k*8**(4-k)-neither
    cases={(0,0):neither,(1,0):missed,(1,1):4096-neither-missed}
    if force:
        cases={(0,1):neither,(1,1):4096-neither}
    return {z:t for z,t in cases.items() if t}


def push(law,other,states,prob):
    # r contains total mass followed by twice the disagreement mass at each site.
    out={}
    for (s,t),r in states.items():
        mass=r[0]
        for u in SITES:
            nx,b=put(law,s,u)
            ny,c=put(other,t,u)
            obj=out.setdefault((nx,ny),[0]*5)
            obj[0]+=mass*(D//8)
            for i in SITES:
                n=((b>>i)&1)+((c>>i)&1)
                obj[1+i]+=((r[i+1],mass,0)[n])*(D//8)
        for i,j in PAIRS:
            z=r[:]
            z[i+1]=z[j+1]
            for (a,b),weight in prob.items():
                nx=copy(law,s,i,j,a)
                ny=copy(other,t,i,j,b)
                obj=out.setdefault((nx,ny),[0]*5)
                for h,value in enumerate(z):
                    obj[h]+=value*weight
    return out


def endings(law,other,states,prob,n):
    answer=[0,0]
    for (s,t),r in states.items():
        for i,j in PAIRS:
            for (a,b),weight in prob.items():
                tx=copy(law,s,i,j,a)
                ty=copy(other,t,i,j,b)
                for h in (0,1):
                    src,dst=(i,j) if h==0 else (j,i)
                    x=put(law,tx,src)[1]
                    y=put(other,ty,src)[1]
                    affected=((x>>dst)&1)+((y>>dst)&1)
                    # Both i and j have j's mark after Copy inside each system.
                    answer[h]+=(r[1+j],r[0],0)[affected]*weight
    return [F(v,2*12*4096*D**n) for v in answer]


def exact(law,k=0,force=False,other=None):
    other=other or law
    prob=context(k,force)
    states={(start(law),start(other)):[1,0,0,0,0]}
    target=[]
    random=[]
    for n in range(1,13):
        states=push(law,other,states,prob)
        if sum(r[0] for r in states.values())!=D**n:
            raise ValueError('lost mass')
        if 6<=n<=10:
            target.append(endings(law,other,states,prob,n))
        if n>=8:
            random.append(F(sum(sum(r[1:]) for r in states.values()),8*D**n))
    ordinary=sum(random)/5
    dest,source=[sum(z)/5 for z in zip(*target)]
    loss=(42*ordinary+43*(dest+source))/128
    return dict(states=len(states),ordinary=float(1-ordinary),dest=float(1-dest),
                source=float(1-source),accuracy=float(1-loss),
                accuracy16=float(1-majority(16)-(1-2*majority(16))*loss),
                clean_errors=[loss.numerator,loss.denominator])


def evaluate():
    records={}
    for mode in KINDS:
        records[mode]={str(k):exact(mode,k) for k in range(5)}
        records[mode]['always']=exact(mode,force=True)
    records['same_trigger']=exact('Subscribe',4,other='Share')
    return records


if __name__=='__main__':
    print(json.dumps(evaluate(),sort_keys=True,separators=(',',':')))
