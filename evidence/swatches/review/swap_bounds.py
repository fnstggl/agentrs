"""Exact agreement on uniform, independently reset 32-token words."""
from functools import lru_cache
from collections import Counter
from math import comb
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json
import subprocess
import sys

def near(a,b):
    return (a^b).bit_count()<=2


def vote(a,b,c):
    return (a&b)|(b&c)|(a&c)


def transition(a,b,c,u,v,w,toggle):
    old=near(a,v)
    if old!=near(b,w):
        return None
    if not old:
        return v,w,v
    if toggle:
        return vote(a,c,v),vote(b,u,w),v
    return a,b,a


def words(d,consensus,length=32):
    delta=(1<<d)-1
    change=[delta if k==0 else 0 if k==delta else k for k in range(64)]
    ids={}
    todo=[]
    @lru_cache(None)
    def identify(a,b,c):
        z=[((a>>i)&1)*4+((b>>i)&1)*2+((c>>i)&1) for i in range(6)]
        left=tuple(sorted(z[:d]))
        left=min(left,tuple(7-x for x in left[::-1]))
        key=(left,tuple(sorted(z[d:])))
        if key not in ids:
            ids[key]=len(todo)
            todo.append((a,b,c))
        return ids[key]
    initial=Counter(identify(x,change[x],x) for x in range(64))
    steps=[]
    for a,b,c in todo:
        next_row=Counter()
        for x in range(64):
            q=transition(a,b,c,change[c],x,change[x],consensus)
            if q is not None:
                next_row[identify(*q)]+=1
        steps.append(next_row)
    tally=[initial[i] for i in range(len(todo))]
    counts=[sum(tally)]
    for _ in range(length-1):
        b=[0]*len(tally)
        for count,row in zip(tally,steps):
            for i,k in row.items():
                b[i]+=k*count
        tally=b
        counts.append(sum(tally))
    return counts,len(todo)


def canonical(a,b,c):
    # Four unordered endpoints grouped into two unordered pairs. Choose each
    # pair and endpoint order, translating its first vertex to zero.
    def rows(a,b,c):
        return tuple(sorted((((a>>i)&1)<<2)|(((b>>i)&1)<<1)|((c>>i)&1) for i in range(6)))
    best=min(rows(*v) for p,q in (((0,a),(b,c)),((b,c),(0,a)))
             for s,t in (p,p[::-1])
             for u,w in (q,q[::-1])
             for v in [(s^t,u^s,w^s)])
    return tuple(sum(((w>>j)&1)<<i for i,w in enumerate(best)) for j in (2,1,0))


def classes(n):
    c=Counter()
    for d in range(1,n+1):
        a=(1<<d)-1
        for b,v in combinations(range(64),2):
            if not b and v==a:continue
            if (b^v).bit_count()<=n:
                c[canonical(a,b,v)]+=32*comb(6,d)
    return c


def distance(d,consensus=True,n=56):
    delta=(1<<d)-1
    change=[delta if k==0 else 0 if k==delta else k for k in range(64)]
    ids={}
    todo=[]
    @lru_cache(None)
    def identify(a,b,c):
        z=[((a>>i)&1)*4+((b>>i)&1)*2+((c>>i)&1) for i in range(6)]
        left=tuple(sorted(z[:d]))
        left=min(left,tuple(7-x for x in left[::-1]))
        key=(left,tuple(sorted(z[d:])))
        if key not in ids:
            ids[key]=len(todo)
            todo.append((a,b,c))
        return ids[key]
    initial=Counter(identify(x,change[x],x) for x in range(64))
    rows=[]
    for a,b,c in todo:
        next_row=Counter()
        for x in range(64):
            j=near(a,x)
            k=near(b,change[x])
            aa=(vote(a,c,x) if consensus else a) if j else x
            bb=(vote(b,change[c],change[x]) if consensus else b) if k else change[x]
            tag=identify(aa,bb,x),int(j!=k)
            next_row[tag]+=1
            if c==x:prev=tag
        rows.append((next_row,prev))
    prev=[0]*len(todo)
    denom=1
    for t in range(n-1,0,-1):
        nxt=[]
        copies=min(t,6)
        for tr,(pid,pbit) in rows:
            vals=[(prev[z]+denom*b,m) for (z,b),m in tr.items()]
            nxt.append((20-copies)*sum(v*m for v,m in vals)+
                       64*((copies-1)*min(v for v,m in vals)+prev[pid]+pbit*denom))
        prev=nxt
        denom*=1280
    return F(sum(prev[k]*m for k,m in initial.items()),64*n*denom),len(todo)


def native(binary,triples):
    s=''.join('%d %d %d %d\n'%t for t in triples)
    raw=subprocess.run([str(Path(binary).resolve())],input=s,text=True,
                       check=True,capture_output=True)
    result=[]
    for line in raw.stdout.splitlines():
        v=list(map(int,line.split()))
        if len(v)!=8 or any(value<0 or value>=1<<64 for value in v):
            raise ValueError('limbs')
        result.append(tuple(sum(w<<(64*i) for i,w in enumerate(v[j:j+4])) for j in (0,4)))
    if len(result)!=len(triples):
        raise ValueError('missing cases')
    return result


def report(binary):
    W=classes(6)
    if len(W)!=281 or sum(W.values())!=2016*2015:
        raise ArithmeticError('swap census')
    native_cases=[(*t,32) for t in W]+[((1<<d)-1,0,0,32) for d in range(1,7)]
    raw=native(binary,native_cases)
    result=dict(double_orbits=len(W),double_weight=sum(W.values()))
    for mode,name in enumerate(('Anchor','Consensus')):
        singles=[words(d,mode)[0][-1] for d in range(1,7)]
        if singles!=[v[mode] for v in raw[-6:]]:
            raise ArithmeticError('single-swap crosscheck')
        delta=[distance(d,mode)[0] for d in range(1,7)]
        minimum=min(*delta,F(62,64)**56)
        out=dict(single_counts=singles,distance_lower=list(map(float,delta)))
        for cap in (16,32):
            e=cap-2
            denominator=64**(32*e)
            mu=F(sum(32*comb(6,d)*singles[d-1]**e for d in range(1,7)),denominator)
            fac2=F(sum(w*raw[j][mode]**e for j,w in enumerate(W.values())),denominator)
            m2=mu+fac2
            out[cap]=dict(mean=float(mu),factorial_second=float(fac2),
                          ambiguous_lower=float(mu*mu/m2),
                          exact_failure_lower=float(mu*mu/(mu+m2)),
                          tick_error_lower=float(minimum*mu*mu/(2*(2*m2-mu))))
        result[name]={str(k):v for k,v in out.items()}
    return result


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),sort_keys=True,separators=(',',':')))
