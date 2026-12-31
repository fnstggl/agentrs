"""Integer posterior and squared-risk ordering on the eight-reply Guard tree."""
from functools import cache
from fractions import Fraction as Q
from math import prod
import numpy as np
if __package__:
    from . import reuse_check as r
else:
    import reuse_check as r


@cache
def atoms(code):
    # Multiply all structural probabilities by 5*1024*sum(weights).
    marks=[12 if p==code else 1 for p in r.CODES]
    w=[]
    for v,group in zip(marks,r.s.CLASSES):
        n=len(group)**5
        w.extend([2*v*(1024//n)]*n)
    w[-1]+=2*1024*sum(marks)
    w.append(1024*sum(marks))
    r.require(sum(w)==5*1024*sum(marks),'integer prior')
    return np.array(w,np.int64)


@cache
def model(c):
    # Integrate common-denominator likelihoods and price numerators.
    odds=[]
    for p,q in r.a.HEADS:
        odds.append(prod(t**b for t,b in zip((20-p,p,20-q,q),c)))
    return (sum(odds), *[sum(t*v for t,v in zip(odds,col)) for col in zip(*r.a.HEADS)])


def exact_dot(matrix,v):
    # Maximum limb sum is 2^30 * 2147 < 2^42. Binary dot products are
    # integer-exact even through BLAS. Join limbs with Python integers.
    base=2**30
    hi,lo=np.divmod(v,base)
    r.require(np.abs(hi).max()<base,'limb overflow')
    return [int(a)*base+int(b) for a,b in zip(matrix@hi,matrix@lo)]


def rounded(u,v,places):
    a,b=divmod(u*10**places,v)
    return a+int(2*b>v or (2*b==v and a%2))


def solve(x,y,code):
    p=r.s.matrix(x).astype(int)
    counts=p.sum(axis=0)
    hit=np.asarray(y)@p
    rows=np.stack((8-counts-sum(y)+hit,sum(y)-hit,counts-hit,hit),axis=1)
    records=[model(tuple(map(int,c))) for c in rows]
    L,U,V=np.asarray(records,np.int64).T
    w=atoms(code)
    # Every weighted sum below is bounded by the total prior integer
    # mass times 18 price pairs times 20^9, strictly below 2^60.
    bound=int(w.sum())*18*20**9
    r.require(bound<2**60,'integer capacity')
    total=int(w@L)
    by_class=[int(w[a:b]@L[a:b]) for a,b in zip(r.s.ENDS,r.s.ENDS[1:])]
    pair=sorted(range(6),key=lambda j:-rounded(by_class[j],total,13))[:2]
    ids=sorted(int(j) for k in pair for j in range(r.s.ENDS[k],r.s.ENDS[k+1]))
    ids.extend((r.s.WIDTH-2,r.s.WIDTH-1))
    F=r.examples()
    n=len(F)
    scale=20*total
    base=int(w@U)
    M=np.asarray([base+t for t in exact_dot(F,w*(V-U))],np.int64)
    r.require(np.min(M)>0 and np.max(M)<scale,'mixture')
    T=sum(map(int,M))
    T2=sum(int(t)**2 for t in M)
    cross=exact_dot(F.T,M)
    sizes=F.sum(0).astype(int)
    rank=[]
    for i in ids:
        l,u,v=records[i]
        d=20*l
        ones=int(sizes[i])
        loss=scale**2*((n-ones)*u*u+ones*v*v)+T2*d*d
        loss-=2*scale*d*(u*(T-cross[i])+v*cross[i])
        den=n*(scale*d)**2
        rank.append((rounded(loss,den,12),i,loss,den))
    rank.sort()
    _,winner,u,v=rank[0]
    return dict(index=winner,pair=pair,risk=Q(u,v),gap=rank[1][0]-rank[0][0],
                ties=sum(row[0]==rank[0][0] for row in rank))
