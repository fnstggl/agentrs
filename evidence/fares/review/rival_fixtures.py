"""Disjoint engineering trials and an analytic exact-recovery bound."""
from fractions import Fraction
from math import comb,factorial
import json
import resource
import time
import numpy as np

if __package__:
    from . import rival as r
else:
    import rival as r


PARTITIONS=factorial(24)//(factorial(6)**4*factorial(4))
STRESS=(54306,54313,54321)
NORMAL=(54301,54302,54303)


def bound(k,n,count=PARTITIONS):
    """Optimal transcript-slot packing after conditioning on outside symbols."""
    num=0
    for h in range(n+1):
        places=k**h
        weighted=0
        for changes in range(h+1):
            available=count*comb(h,changes)*(k-1)**changes
            taken=min(available,places)
            weighted+=taken*72**(h-changes)
            places-=taken
        num+=comb(n,h)*(9-k)**(n-h)*weighted
    return Fraction(num,count*80**n)


def truth(seed,mode):
    rng=np.random.default_rng(seed)
    raw=rng.permutation(24)//6
    groups=sorted(np.flatnonzero(raw==k).tolist()for k in range(4))
    return [mode,7 if mode==1 else 0,groups if mode>=2 else []],rng


def price(s,word):
    """Absolute clock in a fresh map, directly from the sorted group lists."""
    mode,b,rows=s
    if mode<2:
        return sum(mode==0 or w//4!=b for w in word)
    times={}
    paid=0
    now=0
    for token in word:
        route,delay=divmod(int(token),4)
        now+=1+delay
        group=next(i for i,members in enumerate(rows)if route in members)
        free=group in times and now-times[group]<=3
        if not free:
            paid+=1
        if not free or mode==3:
            times[group]=now
    return paid


def evaluation(seed):
    # Independent from the fixed synthetic projection sample and the meter.
    rng=np.random.default_rng(seed)
    iid=4*rng.integers(24,size=(256,12))+rng.integers(4,size=(256,12))
    route=rng.integers(24,size=(256,16))
    stay=rng.random((256,16))<.4
    for i in range(256):
        for j in range(1,16):
            if stay[i,j]:
                route[i,j]=route[i,j-1]
    return iid.tolist()+(4*route+rng.integers(3,size=(256,16))).tolist()


def assess(tape,s,sign,n,seed):
    words=tape['x'][:n]
    bills=tape['y'][:n]
    begin=time.process_time()
    fitted,work=r.solve(words,bills)
    cpu=time.process_time()-begin
    tests=evaluation(seed)
    required=[sign*price(s,w)for w in tests]
    assert r.sha([words,bills])==work['input']
    assert work['errors']==sum(price(fitted,w)!=abs(y)for w,y in zip(words,bills))
    choices={}
    for tag,a in [('peak',work['peak']),('medoid',work['medoid']),('projected',fitted)]:
        def loss(h):
            return sum(min(4,abs(h*price(a,w)-y))for w,y in zip(words,bills))
        h=1 if loss(1)<=loss(-1)else -1
        costs=[min(abs(h*price(a,w)-t),4)for w,t in zip(tests,required)]
        choices[tag]=dict(q=1-sum(costs)/2048,exact=costs.count(0),identity=(a==s),
                          orientation=h,estimate=a)
    return dict(cpu=cpu,n=n,paid=r.sha([words,bills]),errors=work['errors'],
                minimum_seen=work['best'],law=work['mass'],ess=work['ess'],
                work=r.sha(work),extended=sum(v['extended']for v in work['runs']),
                pruned=sum(v['dropped']for v in work['runs']),choices=choices)


def run(seed,mode,sign=-1,mixed=0):
    s,rng=truth(seed,mode)
    if mixed:
        words=rng.integers(96,size=(mixed,8)).tolist()
        words[:2]=r.OPEN
    size=mixed or 32
    noise=((rng.random(size)<.1)*rng.integers(1,9,size)).tolist()
    x,y=[],[]
    def ask(word):
        assert type(word)is list and len(word)==8
        assert all(type(j)is int and 0<=j<96 for j in word)
        value=sign*((price(s,word)+noise[len(x)])%9)
        x.append(word[:])
        y.append(value)
        return value
    if mixed:
        for word in words:
            ask(word)
        t=dict(x=x,y=y)
        spent=0.
    else:
        begin=time.process_time()
        t=r.buyer(ask)
        spent=time.process_time()-begin
        assert x==t['x']and y==t['y']and len(t['events'])==32
        for j,log in enumerate(t['events']):
            assert log['n']==j and log['before']==r.sha([x[:j],y[:j],x[j]])
            assert type(log['forecast'])is int and abs(log['forecast'])<=8
        json.dumps(t,allow_nan=False)
    assert x[:2]==r.OPEN
    return dict(seed=seed,mode=mode,sign=sign,direct_random=mixed,acquisition=spent,
                sample='mixed'if mixed else 'stress'if seed in STRESS else 'initial',
                event_log=r.sha(t),noise=[i for i,z in enumerate(noise)if z],
                release=[assess(t,s,sign,n,seed) for n in ([mixed]if mixed else (16,32))])


def main():
    estimates={name:{str(n):float(bound(k,n-2)) for n in (16,32)}
               for name,k in [('Issue',7),('Extend',8)]}
    trials=[run(g,m) for g in NORMAL+STRESS for m in (2,3)]
    trials.extend([run(54301,0,1),run(54301,0),run(54301,1)])
    trials.extend(run(54301,m,1,n)for m in (2,3)for n in (16,32))
    report=dict(partitions=PARTITIONS,population_ceiling=estimates,trials=trials,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()
