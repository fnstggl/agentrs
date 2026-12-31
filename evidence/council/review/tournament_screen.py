"""Mode test plus a check against an independent unrelated order. No case inputs."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb,factorial
if __package__:
    from . import appeal_probe as probe
else:
    import appeal_probe as probe


def path(roles,beats):
    line=[]
    for v in roles:
        k=next((j for j,u in enumerate(line) if beats(u,v)),len(line))
        line.insert(k,v)
    return line


def orders(beats):
    return probe.probes()[:4]+[path(range(j,j+9),beats) for j in (3,12)]


def decide(y):
    if len(y)!=6 or any(len(row)!=8 or any(type(v) is not int or v not in (0,1)
                                          for v in row) for row in y):
        raise ValueError('six binary vectors')
    out=probe.short_decision(y[:4])
    n=sum(t^out['flip'] for w in y[4:] for t in w)
    return dict(out,votes=n,accept=n>=10)


@cache
def frequencies(n,l,p):
    return Counter((j>l,j>p) for j in range(1,n+1))


def count_yes(n,state,appeal):
    groups=[frequencies(n,l,p) for l,p in state]
    result=0
    for a,b,c in product(*groups):
        if a[0]+b[0]+c[0]>=2 or appeal and a[1]+b[1]+c[1]>=2:
            result+=groups[0][a]*groups[1][b]*groups[2][c]
    return result


def majority(appeal,length=9):
    # Store whole polynomials as one integer. Every coefficient through
    # this length is at most (9!)^3 < 2^56. Sort to quotient voter labels.
    if length<2 or length>9:
        raise ValueError('length')
    base=1<<56
    states={((1,1),)*3:1}
    for n in range(2,length):
        transitions=Counter()
        votes=list(product(range(1,n+1),repeat=3))
        for ((i,a),(j,b),(k,c)),weights in states.items():
            for s,t,u in votes:
                yes=(s>i)+(t>j)+(u>k)>=2 or appeal and (s>a)+(t>b)+(u>c)>=2
                if yes:
                    key=tuple(sorted(((s,s),(t,t),(u,u))))
                elif appeal:
                    key=tuple(sorted(((i+(s<=i),s),(j+(t<=j),t),(k+(u<=k),u))))
                else:
                    q,r,w=i+(s<=i),j+(t<=j),k+(u<=k)
                    key=tuple(sorted(((q,q),(r,r),(w,w))))
                transitions[key]+=weights*base if yes else weights
        states=transitions
    full=0
    for state,mass in states.items():
        a=count_yes(length,state,appeal)
        full+=mass*((length**3-a)+base*a)
    histogram=[full>>(56*i)&(base-1) for i in range(length)]
    if sum(histogram)!=factorial(length)**3:
        raise ArithmeticError('path count')
    return histogram


def convolution(a,b):
    result=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            result[i+j]+=x*y
    return result


def record_counts(n):
    result=[1]
    for i in range(2,n+1):
        result=convolution(result,[i-1,1])
    return result


def binom(n,p):
    return [comb(n,i)*F(p,100)**i*F(100-p,100)**(n-i) for i in range(n+1)]


def price():
    sign=sum(binom(16,15)[8:])
    rows={}
    tails=[sum(convolution(binom(i,97),binom(16-i,15))[10:]) for i in range(17)]
    for k,values in [('Route',record_counts(9)),('Leader',majority(False)),('Appeal',majority(True))]:
        full=convolution(values,values)
        errors=sum(f*t for f,t in zip(full,tails))/sum(full)
        rows[k]=dict(counts=values,independent_accept_upper=float(sign+errors))
    rows['true_reject_upper']=float(sign+sum(binom(16,15)[7:]))
    return rows


if __name__=='__main__':
    import json
    print(json.dumps(price(),sort_keys=True,separators=(',',':')))
