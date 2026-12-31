"""Exact ring and fair-channel calculations using integers and rationals."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from math import comb,factorial,log2
import json

N=factorial(9)//2


def decays(length=24):
    def avg(q):
        return sum(q**i for i in range(length))/length
    a=1-avg(F(4,5))
    b=1-2*avg(F(9,10))+avg(F(4,5))
    c=(1-avg(F(7,10)))/3
    return a,b,c


def rings():
    for body in permutations(range(1,10)):
        if body[0]<body[-1]:
            yield (0,)+body


def overlaps():
    hist=Counter()
    for ring in rings():
        edge=[int((i-j)%10 in (1,9)) for i,j in zip(ring,ring[1:]+(0,))]
        double=sum(a*b for a,b in zip(edge,edge[1:]+edge[:1]))
        single=2*(sum(edge)-double)
        hist[double,single]+=1
    if sum(hist.values())!=N or hist[10,0]!=1:
        raise ArithmeticError('cycles')
    return hist


def activity(agreement,length=12):
    # Address 0 has neighbors 9,1 and so on. Count active ticks.
    neighbors=[(1<<((i-1)%10))|(1<<((i+1)%10)) for i in range(10)]
    todo={(0,0):1}
    for _ in range(length):
        after=Counter()
        for (seen,a),ways in todo.items():
            for i,u in enumerate(neighbors):
                active=(seen&u)==u if agreement else bool(seen&u)
                after[seen|(1<<i),a+active]+=ways
        todo=after
    h=Counter()
    for (_,a),ways in todo.items():
        h[a]+=ways
    if sum(h.values())!=10**length:
        raise ArithmeticError('motion')
    return [h[i] for i in range(max(h)+1)]


def convolution(p,n):
    q=[1]
    for _ in range(n):
        after=[0]*(len(p)+len(q)-1)
        for a,w in enumerate(p):
            for b,z in enumerate(q):
                after[a+b]+=w*z
        q=after
    return q


def likelihood(h):
    # Scaled to common denominators 2^M and 4^M times sum(h).
    m=len(h)-1
    threes=[3**i for i in range(m+1)]
    orders=sorted(((a,j) for a,v in enumerate(h) if v for j in range(a+1)),
                  key=lambda pair:pair[1]*log2(3)-pair[0],reverse=True)
    previous=threes[-1]
    for a,j in orders:
        ratio=threes[j]<<(m-a)
        if ratio>previous:
            raise ArithmeticError('likelihood ordering')
        previous=ratio
        mass=h[a]*comb(a,j)<<(m-a)
        yield mass,ratio


def upper(h,values,rings=N):
    # Couple the ordered quality law to the likelihood by extremal ranks.
    ranks=sorted(values.items(),reverse=True)
    if sum(values.values())!=rings:
        raise ArithmeticError('quality law')
    q=sum(h)<<(len(h)-1)
    p=q<<(len(h)-1)
    limits=iter(likelihood(h))
    amount=0
    total=0
    hit=0
    for k,(score,size) in enumerate(ranks):
        left=size*q
        paid=0
        while left:
            if not amount:
                probability,ratio=next(limits)
                amount=probability*rings
            used=min(amount,left)
            left-=used
            amount-=used
            paid+=used*ratio
        if not k:
            hit=F(paid,p*rings)
        total+=paid*score
    if amount or next(limits,None) is not None:
        raise ArithmeticError('incomplete ranks')
    return hit,total/(p*rings)


def rounded_up(x):
    unit=10**12
    return ((unit*x.numerator+x.denominator-1)//x.denominator)/unit


def report():
    hist=overlaps()
    a,b,c=decays()
    result=dict(rings=N,total_structural=4*N,coefficients=list(map(float,(a,b,c))))
    for vote,name in enumerate(('Recent','Agreement')):
        counts=activity(vote)
        values=Counter()
        norm=b if vote else a
        for (s,t),w in hist.items():
            base=(s*norm+(0 if vote else t*c))/10
            values[1-(norm-base)/2]+=w
        worst_gap=1-sorted(values)[-2]
        mean=F(sum(i*v for i,v in enumerate(counts)),10**12)
        if mean!=12*decays(12)[vote]:
            raise ArithmeticError('active count')
        now=result[name]=dict(activity=counts,neutral_loss=float(norm/4),
                              closest_wrong_loss=float(worst_gap),mean_active=float(mean))
        for n in (16,32):
            report={}
            for kind,h in (('Uniform',convolution(counts,n-2)),
                           ('adaptive',[0]*((n-2)*(len(counts)-1))+[1])):
                exact,quality=upper(h,values)
                report[kind]=dict(exact_upper=rounded_up(exact),
                                  complete_quality_upper=rounded_up(quality),
                                  exact_failure_lower=float(1-exact))
            now[str(n)]=report
    return result


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
