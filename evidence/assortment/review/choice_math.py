"""Static swap certificates and third-order information from Sticky offers."""
import ctypes as ct
from collections import Counter
from itertools import combinations,permutations,product
from math import log,sqrt,comb
from pathlib import Path
import json
import sys
import numpy as np

N=16384
SEED=83642104


def check(v):
    if not v:
        raise ValueError('counterexample')


def answer(rows,menus,sticky=True):
    h=[0]*8
    for p in rows:
        last=None
        for m in menus:
            if last is None or not sticky or not m>>last&1:
                last=next(i for i in p if m>>i&1)
        h[last]+=1
    return h


def alternate(mask):
    # Menus of size two through four. For a fixed target, each Static
    # profile differs from its twin only in the target tally.
    indices=[i for i in range(8) if mask>>i&1]
    a,b,*tail=indices
    check(len(tail)<=2)
    outside=[i for i in range(8) if not mask>>i&1]
    x,y=[],[]
    for j in range(1<<len(tail)):
        pre=outside+[t for r,t in enumerate(tail) if j>>r&1]
        post=[t for t in tail if t not in pre]
        edge=[a,b] if j.bit_count()%2==0 else [b,a]
        x.append(pre+edge+post)
        y.append(pre+edge[::-1]+post)
    extra=[list(range(8))]*(6-len(x))
    return x+extra,y+extra


def contrast(ask,pairs):
    # Sum disjoint events indexed by the order of the distinct required winners.
    wins=sorted({a for a,b in pairs})
    check(1<=len(wins)<=3 and all(a!=b for a,b in pairs))
    total=0
    for order in permutations(wins):
        rank={a:i for i,a in enumerate(order)}
        if any(b in rank and rank[b]>=rank[a] for a,b in pairs):
            continue
        tests=[1<<a for a in order]
        for i in range(1,len(order)):
            tests[i]|=1<<order[i-1]
        for loser in {b for a,b in pairs}-set(order):
            i=min(rank[a] for a,b in pairs if b==loser)
            tests[i]|=1<<loser
        w=order[-1]
        if len(tests)==1:
            total+=ask(tests*3)[w]
        elif len(tests)==2:
            a,b=tests
            total+=ask([b]*3)[w]-ask([a,b,b])[w]
        else:
            a,b,c=tests
            total+=ask(tests)[w]-ask([b,b,c])[w]
    return total


def static_examples():
    total=0
    for s in range(1,256):
        if 2<=s.bit_count()<=4:
            x,y=alternate(s)
            different=[i for i in range(1,256) if answer(x,[i])!=answer(y,[i])]
            check(different==[s])
            total+=1
    base=list(range(8))
    x=[base,[1,0,3,2,4,5,6,7]]+[base]*4
    y=[[0,1,3,2,4,5,6,7],[1,0,2,3,4,5,6,7]]+[base]*4
    check(all(answer(x,[m])==answer(y,[m]) for m in range(1,256)))
    witness=[12,7,7]
    pair=[answer(u,witness) for u in (x,y)]
    check(pair[0]!=pair[1])
    return dict(mandatory=total,static_equivalent=[x,y],sticky=witness,replies=pair)


def domains(profile):
    pairs=[]
    for voter in profile:
        blocked=0
        for a,b in zip(voter,voter[1:]):
            pair=1<<a|1<<b
            pairs.append({m for m in range(1,256) if m&pair==pair and not m&blocked})
            blocked|=1<<a
    return pairs


def verify(offers,code):
    seen=set()
    for i in range(42):
        if code>>i&1:
            a=offers[i]
            check(a and not a&seen)
            seen.update(a)
    check(code>>42==0)


def certificate(path):
    rng=np.random.default_rng(SEED)
    data=rng.random((N,6,8)).argsort(2).astype('u1')
    native=ct.CDLL(str(Path(path).resolve()))
    native.certificate.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
    native.certificate.restype=None
    u=np.zeros(N,dtype='u8')
    native.certificate(N,data.ctypes.data,u.ctypes.data)
    sizes=Counter()
    best=0
    fee=0.
    # Verify every emitted conflict certificate with integer set intersections.
    for p,v in zip(data.tolist(),u.tolist()):
        need=[]
        for order in p:
            prior=0
            for a,b in zip(order,order[1:]):
                if v>>len(need)&1:
                    need.append(((1<<a)|(1<<b),prior))
                else:
                    need.append(None)
                prior|=1<<a
        w=[pair for pair in need if pair is not None]
        check(all(a&d or c&b for (a,b),(c,d) in combinations(w,2)))
        check(v.bit_count()==len(w))
        sizes[len(w)]+=1
        fee+=max(len(w)-14,0)
        if len(w)>best:
            best=len(w)
            example=dict(rankings=p,positions=[i for i,x in enumerate(need) if x])
            verify(domains(p),v)
    # One-sided Hoeffding, simultaneous for a rate and for the normalized shortage.
    epsilon=sqrt(log(40)/(2*N))
    short=max(fee/N-28*epsilon,0.)
    rare=.5/255+.5/(3*comb(8,2))
    return dict(seed=SEED,layouts=N,packing=dict(sizes),example=example,
                lower_frequency_95=max(0.,sum(v for n,v in sizes.items() if n>14)/N-epsilon),
                mean_shortage=fee/N,lower_shortage_95=short,
                exact_error_lower_95=short/84,mean_loss_lower_95=short*rare/72)


if __name__=='__main__':
    print(json.dumps(dict(simple=static_examples(),packing=certificate(sys.argv[1])),
                     sort_keys=True,separators=(',',':')))
