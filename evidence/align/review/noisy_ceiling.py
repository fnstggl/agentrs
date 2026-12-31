"""Conditional tool for the uniform acquisition law. Synthetic inputs only."""
import ctypes as ct
import json
from itertools import product
from math import prod
from pathlib import Path
import random
import sys

def score(word,pairs,mode):
    # If edit, a mismatch and an unpaired stroke each cost one edit.
    # Subtract the distance from the current reference prefix length.
    p=[0]*(len(pairs)+1)
    out=[]
    for x in word:
        q=[0]
        for j,pair in enumerate(pairs):
            q.append(max(p[j]+(x in pair),q[-1],p[j+1]-mode))
        p=q
        out.append(p[-1])
    return tuple(out)


def fixture(r,width=5,test_count=8):
    menu=[]
    for _ in range(8):
        a,*b=r.sample(range(10),width+1)
        menu.append([(a,j) for j in b])
    truth=r.randrange(width**8)
    x=[[s]*12 for s in (0,1)]+[[r.randrange(10) for j in range(12)] for _ in range(30)]
    noise=[(-1,0,0,1)[r.randrange(4)] for _ in range(384)]
    tests=[]
    for _ in range(test_count):
        w=[r.randrange(10)]
        for _ in range(21):
            w.append(w[-1] if r.randrange(5)==0 else r.randrange(10))
        tests.append(w)
    return menu,truth,x,noise,tests


def decode(menu,index):
    w=len(menu[0])
    return [choices[index//(w**(7-i))%w] for i,choices in enumerate(menu)]


def observation(menu,truth,x,noise,mode):
    s=decode(menu,truth)
    return [a+b for a,b in zip((z for w in x for z in score(w,s,mode)),noise,strict=True)]


def load(path):
    lib=ct.CDLL(str(Path(path).resolve()))
    u=ct.POINTER(ct.c_uint8)
    lib.census.argtypes=[ct.c_int,ct.c_int,u,u,ct.POINTER(ct.c_int8),ct.POINTER(ct.c_int)]
    lib.census.restype=ct.c_int
    return lib


def fit(lib,menu,x,y,mode):
    w=len(menu[0])
    if len(menu)!=8 or not 1<=w<=5 or any(len(row)!=w for row in menu):
        raise ValueError('menu')
    if len(x)!=32 or any(len(row)!=12 for row in x) or len(y)!=384:
        raise ValueError('orders')
    opts=(ct.c_uint8*(w*16))(*(v for row in menu for pair in row for v in pair))
    data=(ct.c_uint8*384)(*(u for row in x for u in row))
    reply=(ct.c_int8*384)(*y)
    out=(ct.c_int*(3*w**8))()
    n=lib.census(mode,w,opts,data,reply,out)
    if not 0<n<=w**8:
        raise ValueError('empty support or invalid record')
    return [tuple(out[i:i+3]) for i in range(0,n*3,3)]


def test_fixture(lib):
    r=random.Random(773015061)
    for width in (1,2):
        for mode in (0,1):
            for rep in range(3):
                menu,truth,x,noise,tests=fixture(r,width,1)
                if rep==1:
                    noise=[0]*384
                if rep==2:
                    x[:16]=[[0]*12]*16
                y=observation(menu,truth,x,noise,mode)
                expect=[]
                for j in range(width**8):
                    ref=decode(menu,j)
                    pred=[z for word in x for z in score(word,ref,mode)]
                    loss=[abs(a-b) for a,b in zip(y,pred)]
                    if max(loss[:192])<=1:
                        expect.append((j,loss[:192].count(0),loss.count(0) if max(loss)<=1 else -1))
                if fit(lib,menu,x,y,mode)!=expect:
                    raise ArithmeticError('incomplete native census')


def metrics(rows,menu,tests,mode,cap):
    values=[(ident,1<<w) for ident,w in rows if w>=0]
    if len(values)==1:
        return (1,0.,0.,0.)
    weights=dict(values)
    total=sum(weights.values())
    best=max(weights,key=weights.get)
    votes=[[0]*9 for _ in range(22*len(tests))]
    first=None
    for ident,w in values:
        ref=decode(menu,ident)
        z=[v for word in tests for v in score(word,ref,mode)]
        if ident==best:
            first=z
        for vote,v in zip(votes,z,strict=True):
            vote[v]+=w
    n=len(votes)
    actual=sum(vote[v] for vote,v in zip(votes,first,strict=True))
    opt=sum(max(vote) for vote in votes)
    if not 0<=actual<=opt<=n*total:
        raise ArithmeticError('risk')
    return (len(values),(total-weights[best])/total,(n*total-opt)/(n*total),(n*total-actual)/(n*total))


def interval(m,n):
    # Bounded independent variables, two tails x 12 means.
    from math import log
    def cost(q):
        d=m*log(m/q) if m>0 else 0
        return d+((1-m)*log((1-m)/(1-q)) if m<1 else 0)
    def side(endpoint):
        a,b=m,endpoint
        for _ in range(48):
            u=(a+b)/2
            if u in (0,1) or n*cost(u)>log(480):
                b=u
            else:
                a=u
        return b
    return [side(0),side(1)]


def study(lib,n=1024):
    from math import fsum
    seed=193860253861
    r=random.Random(seed)
    logs={(name,n):[] for name in ('Skip','Edit') for n in (16,32)}
    for _ in range(n):
        menu,truth,x,noise,tests=fixture(r,test_count=16)
        for mode,name in enumerate(('Skip','Edit')):
            y=observation(menu,truth,x,noise,mode)
            rows=fit(lib,menu,x,y,mode)
            if (truth,noise[:192].count(0),noise.count(0)) not in rows:
                raise ArithmeticError('truth')
            for j,cap in enumerate((16,32),1):
                logs[name,cap].append(metrics([(row[0],row[j]) for row in rows],
                                               menu,tests,mode,cap))
    report=dict(seed=seed,histories=n,simulated_goals=16,
                completions_per_fit=5**8,orders_per_history=32,sensor_moves=448,
                reported_channel_values=384)
    for (name,cap),points in logs.items():
        out=dict(ambiguous=sum(s>1 for s,*_ in points),
                 max_support=max(row[0] for row in points),
                 support_sum=sum(row[0] for row in points))
        for i,label in enumerate(('exact_error','vote_error','point_error'),1):
            mean=fsum(row[i] for row in points)/n
            out[label]=dict(mean=mean,simultaneous95=interval(mean,n))
        report[f'{name}_{cap}']=out
    return report


if __name__=='__main__':
    lib=load(sys.argv[1])
    test_fixture(lib)
    print(json.dumps(study(lib),sort_keys=True,separators=(',',':')))
