"""Replay the fixed acquisition and recover graph and head decisions without search imports."""
from functools import lru_cache
from random import Random
from itertools import product
from collections import Counter
import numpy as np
from joints.review import seek_math as m, joint_grades as grades
from joints.review import joint_lineage as lineage
s,h,require=m.s,m.h,m.require
PRICES=m.pol.PRICES


def forest(stream):
    mounts=s.distinct(stream,4)
    bit=stream.getrandbits(1)
    return [2*mounts[0]+bit]+[8+16*stream.randrange(5)+i*4+j
              for i,j in zip(mounts,mounts[1:])]


def conflict(part):
    return [0,5,9+16*part,17+16*part]


def paths():
    source=Random(481823)
    early=s.START+[forest(source) for _ in range(22)]
    matter=[conflict(0),conflict(1)]+[[0,2,9+16*k] for k in range(5)]+[conflict(2)]
    placebo=[forest(source) for _ in range(8)]
    return early+matter,early+placebo


def tariff(x,nx):
    common=s.tariff(x[:24])
    charged=s.tariff(x)
    neutral=s.tariff(nx)
    fork={k:v+neutral[k]-common[k] for k,v in charged.items()}
    require(x[:24]==nx[:24] and common['actions']==138 and charged['actions']==181
            and neutral['actions']==186 and fork['requests']==40,'acquisition')
    return dict(early=s.tariff(x[:16]),common=common,charged=charged,neutral=neutral,fork=fork)


def forks(x,y,nx,ny):
    return {
        'actual':(x,y),
        'repeat':(x[:16]*2,y[:16]*2),
        'neutral':(nx,ny),
        'old':(x[:24]+x[8:16],y[:24]+y[8:16]),
        'mutate':(x,y[:24]+[1-v for v in y[24:]])}


def profile(history):
    p=m.priors(history['priors'])[0,m.INDEX]
    require(abs(p.sum()-1)<1.e-12,'prior')
    return p


def exposure(x,y):
    require(1<=len(x)==len(y)<=32,'prefix size')
    s.tariff(x)
    require(all(type(a) is int and a in (0,1) for a in y),'response')
    return m.choices(x)


@lru_cache(maxsize=4096)
def atomic(n,t,code):
    n1,yes=divmod(code,33)
    counts=(n-t-n1+yes,t-yes,n1-yes,yes)
    require(min(counts)>=0,'counts')
    masses=[]
    for a,b in m.pol.HYPOTHESES:
        v=1
        for count,k in zip(counts,(20-a,a,20-b,b)):
            v*=k**count
        masses.append(v)
    return masses


def exact_state(prior,z,y):
    n,t,codes=m.sufficient(z,y)
    keys,inv=np.unique(codes,return_inverse=True)
    measures=np.asarray([atomic(n,t,int(k)) for k in keys],float)[inv]
    mass=prior[:,None]*measures
    return mass/mass.sum()


def walk(x,y,prior):
    # Read in order for the byte commitments. Verify every state against
    # a fresh histogram fit with integer likelihood numerators.
    z=exposure(x,y)
    w=np.repeat((prior/18)[:,None],18,1)
    snapshots=[]
    largest=0.
    for i,bit in enumerate(y):
        one=PRICES.T[z[i].astype(int)]
        w*=one if bit else 1-one
        w/=w.sum()
        diff=abs(exact_state(prior,z[:i+1],y[:i+1])-w).max()
        largest=max(largest,float(diff))
        snapshots.append(dict(n=i+1,h=s.sha(w.tobytes())))
    require(largest<1e-12,'posterior discrepancy')
    return z,w,snapshots,largest


@lru_cache(1)
def integration():
    x=m.pol.words(418866,2048,True)
    return m.choices(x).astype(float)


def membership(p,pooled):
    group=np.add.reduceat(p,m.CUTS[:-1])
    pair=sorted(range(6),key=lambda i:(-np.round(group[i],13),i))[:2]
    if pooled:
        ids=np.arange(m.M)
    else:
        ids=np.flatnonzero(np.isin(m.INDEX,[*pair,6,7]))
    return group,pair,ids


def choose(prior,z,y,pooled=False):
    # Bin probabilities and structural posterior by exact contingency
    # likelihoods, with a separate expansion of E[(prediction - mean)^2].
    n,low,change=m.weights(*m.sufficient(z,y)).T
    p=prior*n
    p/=p.sum()
    a=low/n
    b=(low+change)/n
    F=integration()
    means=a@p+F@((b-a)*p)
    pos=means@F/len(F)
    neg=means.mean()-pos
    freq=F.mean(0)
    sq=(1-freq)*a*a+freq*b*b
    loss=means@means/len(F)+sq-2*(neg*a+pos*b)
    group,pair,candidates=membership(p,pooled)
    which=int(candidates[np.round(loss[candidates],12).argmin()])
    check=np.square(np.where(F[:,which]>0,b[which],a[which])-means).mean()
    require(abs(loss[which]-check)<1e-12,'loss expansion')
    return dict(index=which,pair=pair,count=len(candidates),
             membership=s.sha(candidates.tobytes()),masses=group.tolist(),p_selected=float(p[which]),
             winning_head=[float(a[which]),float(b[which])],risk=float(check)),loss


def ordered_state(prior,z,y):
    # Match the batched multiplication order when checking pooled byte digests.
    pos=z.sum(0)[:,None]
    hits=(np.asarray(y)@z)[:,None]
    neg=sum(y)-hits
    a,b=PRICES.T
    w=prior[:,None]*a**neg*(1-a)**(len(y)-pos-neg)*b**hits
    w*=(1-b)**(pos-hits)
    return w/w.sum()


def risk_bytes(z,y,state,pooled=False):
    # Preserve the declared exp/log and binary64 reduction order solely
    # for recorded risk digests.
    a,b=PRICES.T
    count=z.sum(0)
    hits=np.asarray(y,float)@z
    c=np.stack((len(y)-count-sum(y)+hits,sum(y)-hits,count-hits,hits),1)
    odds=np.exp(c@np.log(np.array([1-a,a,1-b,b])))
    u,v=((odds@PRICES)/odds.sum(1,keepdims=True)).T
    lo,hi=(state@PRICES).T
    f=integration()
    mu=lo.sum()+f@(hi-lo)
    if pooled:
        return np.square(u+f*(v-u)-mu[:,None]).mean(0)
    return u*u-2*u*mu.mean()+mu@mu/len(f)+(v-u)*((v+u)*f.mean(0)-2*(mu@f)/len(f))


def graph(program,words,index=None):
    if index is not None:
        lineage.point(program,index)
    z,c=grades.graph(program,words)
    require(program['hash']==s.sha(program['raw'].encode()),'graph hash')
    require(all(program[k]==c[k] for k in ('bytes','cells','nodes') if k in program),'graph size')
    return z,c


def quality(rec,z,y,truth,digest,usable=True):
    count=len(y)
    require(len(z)==count+256,'readout size')
    paid=z[:count]
    padded=paid+[0]*(32-count)+z[count:]
    return grades.score(rec,padded,y,truth,digest,usable)
