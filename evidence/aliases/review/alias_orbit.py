"""Uniform-context stress task. Bound projective accuracy of any terminal-bit function."""
from math import comb
from itertools import combinations
from functools import lru_cache
from fractions import Fraction
from collections import Counter

SIZE=4096
MASK=[sum(1<<q for q in range(SIZE) if q>>i&1) for i in range(12)]


def emits(a,b,c):
    return MASK[a]&MASK[b]&~MASK[c]


def rules(flags):
    if not flags:
        yield 0
        return
    i=flags[0]
    for u,v in combinations(flags[1:],2):
        remainder=tuple(p for p in flags[1:] if p!=u and p!=v)
        chips=emits(i,u,v),emits(u,v,i),emits(i,v,u)
        inner=small(remainder) if len(remainder)<=6 else rules(remainder)
        for tail in inner:
            yield tail|chips[0]
            yield tail|chips[1]
            yield tail|chips[2]


@lru_cache(None)
def small(flags):
    return tuple(rules(flags))


def orbit():
    ref=0
    for i in range(0,12,3):
        ref|=emits(i,i+1,i+2)
    hist=Counter()
    near=[]
    for row in rules(tuple(range(12))):
        d=(row^ref).bit_count()
        hist[d]+=1
        if min(d,SIZE-d)<=2*(SIZE//10):
            near.append(row)
    small.cache_clear()
    if sum(hist.values())!=1247400 or hist[0]!=1 or SIZE in hist:
        raise ValueError('controller count')
    return hist,near


def bound(size,n,list_length):
    cap=list_length*2**n
    value=0
    for d in range(n+1):
        used=min(cap,size*comb(n,d))
        value+=used*15**(n-d)
        cap-=used
        if not cap:
            break
    return Fraction(value,size*16**n)


def clique(near,r):
    # A ball about any guessed bit, intersected with the legal functions, is
    # a clique for distance 2r. All nonempty such cliques can be rotated
    # to include the reference.
    n=len(near)
    def adjacent(i,j):
        d=(near[i]^near[j]).bit_count()
        return min(d,SIZE-d)<=2*r
    higher=[sum(1<<j for j in range(i+1,n) if adjacent(i,j)) for i in range(n)]
    top=0
    def extend(rest,got):
        nonlocal top
        top=max(top,got)
        while got+rest.bit_count()>top:
            v=rest&-rest
            rest-=v
            extend(rest&higher[v.bit_length()-1],got+1)
    extend((1<<n)-1,0)
    return top


def stress():
    hist,near=orbit()
    worst=clique(near,SIZE//10)
    projective=Counter()
    for r,m in hist.items():
        projective[min(r,SIZE-r)]+=m
    M=sum(projective.values())
    result={}
    for n in (14,30):
        error=0
        members=0
        for r in range(SIZE//2):
            members+=projective[2*r]+projective[2*r-1]
            raw=bound(M,n,members)
            success=bound(M,n,min(worst,members)) if r<=SIZE//10 else raw
            error+=1-success
            if r==SIZE//10:
                result[str(n+2)]=dict(ninety=float(success),max_members=members,clique=worst,coarse=float(raw))
        result[str(n+2)]['mean_upper']=float(1-error/SIZE)
    return dict(count=M,distances=len(hist),second=sorted(hist)[1],largest=max(hist),bounds=result)


if __name__=='__main__':
    print(stress())
