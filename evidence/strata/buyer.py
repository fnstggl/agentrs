"""Choose under a paid prefix. All forecasts use the calibrated orientation."""
from time import process_time
import numpy as np
from lab.graph import check
from work.route import canonical,digest
from . import pooled,model
from .compile import normalize,OLD

BUYERS=('passive','coded','active')


def sha(x):
    return digest(canonical(x))


def encode(sites,widths,guards):
    t=[v for i,k in zip(sites,widths,strict=True) for _ in range(k) for v in ([i,192] if guards else [i])]
    check(len(t)<=32)
    return t+[192]*(32-len(t))


def code(x):
    return encode(x,[1,2,4,8],True)


def fixed(prefix,random):
    return [[s for t in prefix[1][::2] for s in [t,t]]]+[code(x) for x in random]


def uncertainty(sites,p,rng):
    # Draw four sites per guarded word. Downweight duplicate and
    # complementary response patterns after every draw.
    x=sites[:,:192].astype(float)
    x-=p@x
    gram=x.T@(p[:,None]*x)
    var=np.maximum(0,gram.diagonal())
    penalty=1-np.clip(gram**2/(1.e-12+np.outer(var,var)),0,1)
    score=np.tile(var+.0001,(96,1))
    choices=[]
    for _ in range(4):
        cdf=np.cumsum(score,axis=1)
        select=(cdf<rng.random((96,1))*cdf[:,-1:]).sum(1)
        check(np.max(select)<192)
        choices.append(select)
        score*=.02+penalty[select]
    return [code(q) for q in np.stack(choices,1).tolist()]


def candidates(passive,coded,sites,p,step):
    rng=np.random.default_rng(898327+step)
    full=rng.integers(192,size=(96,32)).tolist()
    sparse=[code(q) for q in rng.integers(192,size=(96,4)).tolist()]
    powers=[encode(q,rng.permutation([1,2,4,8,16]).tolist(),False)
            for q in rng.integers(192,size=(96,5)).tolist()]
    bursts=[encode(q,[1,1,2,2,4,4,8,10],False) for q in rng.integers(192,size=(96,8)).tolist()]
    return [coded,passive]+full+sparse+powers+bursts+uncertainty(sites,p,rng)


def choose(kind,rows,passive,coded):
    observations,head=normalize(rows)
    old=model.fits(OLD,observations)
    state={}
    if kind=='active' and not head:
        bank,mass,state=pooled.bank(observations,fast=True)
        if old:
            bank.append(OLD)
            mass=[v*.5 for v in mass]+[.5]
    else:
        bank,mass=[OLD],[1.]
    p=np.asarray(mass)
    check(abs(float(p.sum())-1)<1.e-6 and p.min()>=0)
    if kind=='active':
        sites=model.field([z[:2] for z in bank])
        offers=candidates(passive,coded,sites,p,len(rows))
    else:
        offers=[dict(coded=coded,passive=passive)[kind]]
    pred=model.predict(bank,offers)
    address=pred+33*np.arange(len(offers))
    counts=np.bincount(address.ravel(),weights=np.repeat(p,len(offers)),minlength=33*len(offers)).reshape(-1,33)
    entropy=-(counts*np.log2(np.maximum(counts,1.e-120))).sum(1)
    # Equal histograms up to a permutation sometimes differ in the
    # final floating point bit. Declare a 1e-12 bit tie.
    pick=int(np.round(entropy,12).argmax())
    decision=dict(prefix=sha(rows),old=old,head=head,bank=sha(bank),weights=sha(mass),stats=state,
                  menu=sha(offers),count=len(offers),forecasts=digest(pred.astype('u1').tobytes()),
                  evaluated=pred.size,pick=pick,expected=counts[pick].tolist(),
                  gains=digest(entropy.astype('<f8').tobytes()),entropy=float(entropy[pick]),
                  fixed=float(entropy[0]),passive=float(entropy[min(1,len(offers)-1)]),
                  question=offers[pick])
    return decision


def buy(kind,start,passive,codes,ask):
    tick=process_time()
    rows=[[w,ask(w)] for w in start]
    plan=fixed(start,codes)
    log=[]
    for u,v in zip(passive,plan,strict=True):
        d=choose(kind,rows,u,v)
        seal=sha(d)
        q=d['question']
        r=ask(q)
        rows.append([q,r])
        log.append(dict(decision=d,seal=seal,prob=d['expected'][64-r if d['head'] else r]))
    check(len(rows)==16)
    return rows,dict(log=log,cpu=process_time()-tick)
