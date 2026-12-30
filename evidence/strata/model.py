"""Public solver operations. No access to the strip generator or private tests."""
from functools import lru_cache
from itertools import product
import numpy as np
from lab.graph import check
from .compile import OLD


def field(paths):
    a=np.asarray(paths)
    check(a.ndim==3 and a.shape[1:]==(2,16))
    return np.pad((abs(a[:,:,:,None]-np.arange(12))<=1).any(1).reshape(len(a),192),((0,0),(0,1)))


def counts(hit,words):
    v=hit[:,words]
    d=v.sum(-1,dtype=np.int16)
    return d,d-(v[:,:,1:]&v[:,:,:-1]).sum(-1,dtype=np.int16)


def predict(specs,questions):
    cover=field([s[:2] for s in specs])
    dose,runs=counts(cover,np.asarray(questions))
    return np.where(np.asarray([s[2] for s in specs])[:,None],runs,dose)


def fits(spec,rows):
    q,y=zip(*rows)
    return bool((predict([spec],q)[0]==y).all())


def losses(paths,q,y):
    hit=field(paths)
    return np.stack([np.square(a-y).sum(1) for a in counts(hit,q)],1)


@lru_cache(1)
def library():
    bank=[]
    for a in product(range(12),repeat=4):
        if any(abs(x-y)>5 for x,y in zip(a,a[1:])):
            continue
        p=[((5-t)*x+t*y+2)//5 for x,y in zip(a,a[1:]) for t in range(5)]+[a[-1]]
        bank.append([p,p])
    return np.array(bank,dtype=np.int8)


@lru_cache(1)
def random():
    rng=np.random.default_rng(73385944)
    p=np.empty((8192,2,16),dtype=np.int8)
    p[:,:,0]=rng.integers(0,12,p.shape[:2])
    for k in range(1,16):
        p[:,:,k]=np.clip(p[:,:,k-1]+rng.integers(-1,2,p.shape[:2]),0,11)
    return p


@lru_cache(2048)
def sections(a,b,n):
    # -1 is free at the boundary. No multiplicity from reflected proposals.
    if not n:
        return [()] if a<0 or b<0 or abs(a-b)<=1 else []
    choices=range(12) if a<0 else range(max(0,a-1),min(12,a+2))
    return [(x,*tail) for x in choices for tail in sections(x,b,n-1)]


def sweep(p,mode,q,y):
    trace=[]
    for order in (range(0,16,4),range(12,-1,-4)):
        for side in (0,1):
            for start in order:
                stop=start+4
                a=int(p[side,start-1]) if start else -1
                b=int(p[side,stop]) if stop<16 else -1
                moves=sections(a,b,4)
                trials=np.repeat(p[None],len(moves),axis=0)
                trials[:,side,start:stop]=moves
                loss=losses(trials,q,y)[:,mode]
                j=int(np.argmin(loss))
                cost=int(loss[j])
                trace.append([side,start,len(moves),j,cost])
                p=trials[j].copy()
                if not cost:
                    return p,trace
    return p,trace


def solve(rows):
    q,y=map(np.asarray,zip(*rows))
    proposals=dict(start=OLD)
    info={}
    best=None
    for name,bank in (('library',library()),('random',random())):
        loss=losses(bank,q,y)
        index=int(loss.argmin())
        j,mode=divmod(index,2)
        proposals[name]=bank[j].tolist()+[mode]
        log=[]
        for mode in (0,1):
            k=int(loss[:,mode].argmin())
            candidate,trace=sweep(bank[k].copy(),mode,q,y)
            score=trace[-1][-1]
            check(score<=loss[k,mode])
            log.append(dict(index=k,loss=int(loss[k,mode]),trace=trace))
            if best is None or score<best:
                proposals['local']=candidate.tolist()+[mode]
                best=score
        info[name]=dict(size=len(bank),chosen=index,starts=log)
    info['candidates']=sum(2*v['size']+sum(sum(step[2] for step in m['trace'])
                               for m in v['starts']) for v in info.values())
    info['best']=best
    check(int(np.square(predict([proposals['local']],q)[0]-y).sum())==best)
    return proposals,info
