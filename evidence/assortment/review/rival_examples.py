"""Synthetic clock and coverage checks. No production cases or goals."""
from hashlib import sha256
from itertools import combinations
import ctypes as ct
import json
import random
import resource
import sys
import time

if __package__:
    from . import rival
else:
    import rival


def seal(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def ranks_at(seed):
    rng=random.Random(seed)
    return [rng.sample(range(8),8) for _ in range(6)]


def tally(mode,ranks,offer):
    result=[0]*8
    for preference in ranks:
        keep=None
        for mask in offer:
            available=[i for i in range(8) if mask&(1<<i)]
            if not mode or keep not in available:
                keep=min(available,key=preference.index)
        result[keep]+=1
    return result


def rotate(values,n):
    return values[-n:]+values[:-n]


def stress(seed,mode):
    g=random.Random(seed)
    ranks=[g.sample(range(8),8) for _ in range(6)]
    x=[[1]*3,[2]*3,[1,1,255],[2,2,255]]
    for i,j in combinations(range(8),2):
        pair=(1<<i)|(1<<j)
        x.append([g.randrange(1,256),g.randrange(1,256),pair] if mode else [pair]*3)
    return ranks,x,[tally(mode,ranks,q) for q in x]


def old_boundary(library,mode,x,y):
    fn=ct.CDLL(library).old_cover_limit
    fn.argtypes=[ct.c_int,ct.c_int,ct.POINTER(rival.B),ct.POINTER(rival.B),ct.POINTER(rival.U)]
    row=(rival.U*7)()
    if fn(mode,len(x),*rival._rows(x,y),row):
        raise RuntimeError('limited search')
    return dict(zip(rival.OPS,row))


def goals(seed):
    g=random.Random(44021900+seed)
    for j in range(512):
        if j<256:
            yield [sum(1<<i for i in g.sample(range(8),g.randint(2,4))) for _ in range(6)]
        else:
            yield [g.randrange(1,256) for _ in range(6)]


def distance(a,b):
    return sum(abs(i-j) for i,j in zip(a,b,strict=True))


def grade(model,x,y,held,truth):
    p=[tally(*model,q) for q in x]
    fit=[sum(distance(rotate(z,d),v) for z,v in zip(p,y,strict=True)) for d in range(8)]
    d=fit.index(min(fit))
    diff=[distance(rotate(tally(*model,q),d),target)
          for q,target in zip(held,truth,strict=True)]
    return dict(model=seal(model),head=d,paid=min(fit),restricted=sum(diff[:256]),
                general=sum(diff[256:]),q=1-sum(diff)/6144)


def exercise(seed,kind,mode,ranks,d,orders=None,previous=None):
    x,y,commits=[],[],[]
    def ask(order):
        assert len(order)==3 and all(type(i) is int and 1<=i<=255 for i in order)
        commits.append(seal([x,y,order]))
        z=rotate(tally(mode,ranks,order),d)
        x.append(order[:])
        y.append(z[:])
        return z
    record=dict(seed=seed,kind=kind,mode=mode,offset=d,rankings=seal(ranks))
    if orders is None:
        start=time.process_time()
        log=rival.buyer(ask)
        record['buyer_cpu']=time.process_time()-start
        assert x==log['x'] and y==log['y'] and len(x)==32
        assert commits==[e['before'] for e in log['events']]
        for e in log['events']:
            if e['phase']=='entropy':
                assert sum(n for k,n in e['forecast'])==e['work']['samples']
        record.update(buyer_report=seal(log),work=log['work'])
        assert log['work']['mode']==mode
    else:
        for order in orders:
            ask(order)
    record.update(tape=seal([x,y]),fits=[])
    held=list(goals(seed))
    truth=[rotate(tally(mode,ranks,q),d) for q in held]
    for n in [16,32]:
        start=time.process_time()
        result,info=rival.solve(x[:n],y[:n])
        cost=time.process_time()-start
        assert result[0]==info['medoid'][0]==mode
        a,b=(grade(v,x[:n],y[:n],held,truth) for v in (result,info['medoid']))
        if not info['literal']:
            assert info['estimate']+1e-10>=info['medoid_estimate']
        if info.get('chain'):
            assert info['chain_loss']*2==info['medoid_error']
        else:
            assert info['medoid_error']==0
        fit=dict(n=n,cpu=cost,projected=a,medoid=b,work=seal(info))
        for k in ('literal','classes','leaves','surviving_ranks','exhausted','mask_work',
                  'chain','chain_exact','chain_loss','pair_updates','medoid_error','error'):
            if k in info:
                fit[k]=info[k]
        if previous:
            fit['initial_limit']=old_boundary(previous,mode,x[:n],y[:n])
        record['fits'].append(fit)
    record['peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return record


def run(library):
    result=[]
    for seed in range(51072,51076):
        ranks=ranks_at(seed)
        for mode in (0,1):
            result.append(exercise(seed,'adaptive',mode,ranks,seed%8))
    for d in (0,1):
        result.append(exercise(61020+d,'ascending',0,[list(range(8))]*6,d))
    result.append(exercise(61022,'single',0,[ranks_at(61022)[0]]*6,7))
    for mode in (0,1):
        for seed in range(271113,271117 if not mode else 271115):
            ranks,x,_=stress(seed,mode)
            result.append(exercise(seed,'pairs',mode,ranks,0,x,library))
    return result


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),sort_keys=True,separators=(',',':')))
