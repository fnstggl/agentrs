"""Information limits for two schedules and the homogeneous order census."""
from collections import Counter
from fractions import Fraction as F
from math import log2,fsum
from pathlib import Path
from subprocess import run
import json
import sys

V=(-2,-1,1,2)


def rays(undo):
    # Same address and positive sign on every request.
    state=Counter({(0,(1,1,1,1)):1})
    for _ in range(12):
        after=Counter()
        for (size,p),mass in state.items():
            d=(0,2,3,4)[size]
            for y in (-1,1):
                dest=min(3,size+1) if y>0 else max(0,size-int(undo))
                after[dest,tuple(w*(10+y*d*j) for w,j in zip(p,V))]+=mass
        state=after
    out=Counter()
    for (_,p),mass in state.items():
        out[p]+=mass
    return out


def combine(a,b):
    dst=Counter()
    for u,p in a.items():
        for v,q in b.items():
            dst[tuple(j*k for j,k in zip(u,v))]+=p*q
    return dst


def risks(r,n):
    norm=20**(12*n)
    if any(sum(m*p[i] for p,m in r.items())!=norm for i in range(4)):
        raise ArithmeticError('transcript mass')
    good=sum(m*max(p) for p,m in r.items())
    mae=sum(m*min(sum(w*abs(u-v) for w,v in zip(p,V)) for u in V) for p,m in r.items())
    return F(good,4*norm),F(mae,4*norm)


def repeated(undo):
    one=rays(undo)
    two=combine(one,one)
    three=combine(two,one)
    t=[risks(p,n+1) for n,p in enumerate((one,two,three))]
    # Type sequence 1..13, 1..13, 1..4 after two openings.
    return dict(per_type=[[float(x),float(y)] for x,y in t],
                all_correct=[float(t[0][0]**12),float(t[1][0]**9*t[2][0]**3)],
                expected_gain_mae=[float(t[0][1]),float((3*t[1][1]+t[2][1])/4)])


def patterns(binary):
    rows=run([str(Path(binary).resolve())],text=True,capture_output=True,check=True)
    P=[tuple(map(int,row.split())) for row in rows.stdout.splitlines()]
    if [r[0] for r in P]!=list(range(2048)):
        raise ValueError('pattern count')
    result={}
    for undo,name in enumerate(('Hold','Undo')):
        j=1+2*undo
        best=max(r[j] for r in P)
        loss=min(r[j+1] for r in P)
        if (F(P[0][j],4*20**12),F(P[0][j+1],4*20**12))!=risks(rays(undo),1):
            raise ArithmeticError('direction census')
        result[name]=dict(max_correct=[r[0] for r in P if r[j]==best],
                         min_error=[r[0] for r in P if r[j+1]==loss])
    return result


def profiles():
    # Effective gains include the common orientation. Zero is a real load.
    pop=Counter({(1,0,1,0,0):1,(0,0,1,0,1):1})
    for _ in range(12):
        b=Counter()
        for v,w in pop.items():
            for j in V:
                u=list(v)
                u[2+j]+=1
                b[tuple(u)]+=w
        pop=b
    return pop


def information(undo):
    # Exact unconditional mass at each absolute signal. Condition on the
    # population throughout the order. The signal precedes the request.
    Q=profiles()
    freq=[[0]*9 for _ in range(12)]
    for counts,total in Q.items():
        states={(0,0,0):1}
        for t in range(12):
            after=Counter()
            for q,w in states.items():
                a,b,c=q
                z=2*a+b+c
                freq[t][abs(z)]+=total*w
                after[(b,c,0) if undo else q]+=280*w
                for i in range(-2,3):
                    m=(10+z)*counts[2+i]+(10-z)*counts[2-i]
                    if m:
                        after[i,a,b]+=m*w
            states=after
    if any(sum(row)!=2*4**12*560**t for t,row in enumerate(freq)):
        raise ArithmeticError('profile probabilities')
    def gap(x):
        return 1+x*log2(x)+(1-x)*log2(1-x)
    return fsum(p/sum(row)*gap((10+j)/20) for row in freq for j,p in enumerate(row))


def limits(undo):
    c=information(undo)
    out=dict(bits_upper_per_order=c)
    for n in (16,32):
        entropy=max(0.,2-c*(n-2)/12)
        bound=max((entropy-log2(sum(2**(-s*d/100) for d in range(4))))/(s/100)
                  for s in range(1,2001))
        out[n]=dict(exact_upper=min(1.,(1+c*(n-2))/24),mae_lower=max(0.,bound),
                    no_acceptance=(27/28)**(11*(n-2)))
    return {str(k):v for k,v in out.items()}


def report(binary):
    return dict(orders=patterns(binary),repeated={k:repeated(j) for j,k in
                enumerate(('Hold','Undo'))},uniform={k:limits(j) for j,k in
                enumerate(('Hold','Undo'))})


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),sort_keys=True,separators=(',',':')))
