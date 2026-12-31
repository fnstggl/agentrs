"""Integrated posterior utility and a six-vote kernel projection."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
from itertools import combinations
import math
import os

import numpy as np

TRIPLES=tuple(combinations(range(10),3))
SUPPORT=tuple(sum(1<<i for i in t) for t in TRIPLES)
BASE=np.asarray([1023,*SUPPORT,*[1024+s for s in SUPPORT]])
LAWS=('constant','single','choose','revise')


@lru_cache(1)
def engine():
    lib=ct.CDLL(os.environ['RESOLVER_CHALLENGE_LIB'])
    p,i=ct.c_void_p,ct.c_int
    lib.resolver_buy.argtypes=[p,p,i,p,p,p,p]
    lib.resolver_buy.restype=i
    lib.resolver_fit.argtypes=[p,p,p,i,p,p]
    lib.resolver_fit.restype=None
    return lib


def ptr(x):
    return x.ctypes.data


def mask_answer(word):
    first={}
    last={}
    for token in word:
        j,b=divmod(token,2)
        first.setdefault(j,b)
        last[j]=b
    answer=np.zeros(241,dtype=float)
    answer[0]=word[0]%2 if word else 0
    for i,mask in enumerate(SUPPORT,1):
        for j in first:
            if mask>>j&1:
                answer[i]=first[j]
                answer[i+120]=last[j]
                break
    return answer


@lru_cache(1)
def gram():
    # E[flag_u flag_v] over uniform independent tokens at each future length.
    lookup=np.zeros((2,11,11,11))
    for a in range(11):
        for b in range(11):
            for common in range(max(0,a+b-10),min(a,b)+1):
                union=a+b-common
                absent=1-union/10
                for n in range(12,19):
                    both=1-(1-a/10)**n-(1-b/10)**n+absent**n
                    selected=common*(1-absent**n)/union if union else 0
                    unique=common/10*sum(absent**t*.9**(n-1-t) for t in range(n))
                    lookup[0,a,b,common]+=(both+selected)/28
                    lookup[1,a,b,common]+=(both+unique)/28
    length=np.array([m.bit_count() for m in range(1024)])
    bits=np.arange(1024)
    intersect=length[bits[:,None]&bits[None]]
    A,B=(lookup[d,length[:,None],length[None,:],intersect] for d in range(2))
    full=np.ascontiguousarray(np.block([[A,B],[B,A]]))
    return full,np.ascontiguousarray(full[BASE[:,None],BASE[None]])


class Belief:
    def __init__(self):
        self.fixed=np.ones(121)
        self.joint=np.ones((2,120,120,120))
        self.tmp=np.empty((120,120,120))
        self.work=Counter()

    def observe(self,prediction,normalized):
        good=prediction if normalized else 1-prediction
        self.fixed*=3*good[:121]
        for x,c in zip(self.joint,(good[1:121],good[121:])):
            np.add(c[:,None,None],c[None,:,None]+c[None,None,:],out=self.tmp)
            x*=self.tmp
        self.work.update(updates=1,ordered_triples=2*120**3,deterministic=121)

    def moments(self):
        mu=np.zeros(241)
        second=np.zeros((241,241))
        mu[0]=2*self.fixed[0]
        mu[1:121]=self.fixed[1:]/120
        np.fill_diagonal(second,mu)
        classes=[mu[0],mu[1:121].sum()]
        for i,x in enumerate(self.joint):
            block=slice(1+120*i,121+120*i)
            pairs=x.sum(2)/120**3
            mass=pairs.sum(1)
            classes.append(mass.sum())
            mu[block]+=mass
            second[block,block]+=np.diag(mass/3)+(2/3)*pairs
        norm=mu.sum()
        if not norm>0:
            raise ValueError('no consistent explanation')
        mu/=norm
        cov=second/norm-np.outer(mu,mu)
        self.work.update(marginalizations=1,contracted=2*120**3)
        return mu,cov,dict(zip(LAWS,(np.array(classes)/sum(classes)).tolist()))


def order_word(order,flags):
    n=(flags.bit_length()+1)//2
    before=[]; after=[]
    for i in range(n):
        a=flags>>(2*i)&1
        b=flags>>(2*i+1)&1
        before.append(2*int(order[i])+a)
        if a!=b:
            after.append(2*int(order[i])+b)
    return before+after


def design(m,cov,prior,t,work):
    geom=cov@gram()[1]@cov
    # The exact contractions are symmetric. Remove roundoff asymmetry.
    matrix=np.ascontiguousarray((geom+geom.T)*.5)
    order=np.empty(10,np.int32)
    score=np.zeros(1)
    cost=np.empty(4,np.int64)
    mask=engine().resolver_buy(ptr(m),ptr(matrix),413085+t,ptr(prior),ptr(order),ptr(score),ptr(cost))
    if mask<0:
        raise ValueError('flag enumeration limit')
    word=order_word(order,mask)
    if len(word)>8 or sorted(order.tolist())!=list(range(10)):
        raise ValueError('illegal proposal')
    response=mask_answer(word)
    p=float(m@response)
    utility=float(response@matrix@response)/(p*(1-p)) if 1.e-13<p<1-1.e-13 else 0.
    if abs(utility-score[0])>1.e-9 or utility< -1.e-10:
        raise ValueError('utility')
    work.update(orders=int(cost[0]),valued=int(cost[1]),improvements=int(cost[2]),kernel_products=2)
    return word,order,response,min(1.,max(0.,p)),float(score[0]),cost.tolist()


def probe(ask):
    x=[];y=[];events=[]
    belief=Belief()
    order=np.arange(10,dtype=np.int32)
    for t in range(32):
        if t==0:
            word=[]
            log=dict(raw_probability=.5,orient=True)
        else:
            m,cov,posterior=belief.moments()
            word,order,indicator,p,utility,bill=design(m,cov,order,t,belief.work)
            log=dict(raw_probability=1-p if y[0] else p,normalized=p,gain=utility,
                     families=posterior,search=bill,order=order.tolist(),repeat=word in x)
        events.append(dict(prior=t,word=word.copy(),**log))
        v=ask(word.copy())
        if v not in (0,1):
            raise ValueError('reply')
        x.append(word)
        y.append(int(v))
        if t:
            belief.observe(indicator,y[0]^y[t])
    n=sum(map(len,x))
    belief.work.update(tokens=n,readings=len(x),resets=len(x),actions=2*len(x)+n,
                       fields=2*n,repeated=len(x)-len(set(map(tuple,x))))
    return dict(x=x,y=y,events=events,work=dict(belief.work))


def expand(index):
    if index==1023:
        return ['Plain',[]]
    return ['Revise' if index>=1024 else 'Choose',[j for j in range(10) if index>>j&1]]


def fit(x,y):
    if len(x)!=len(y) or len(y) not in (16,32) or x[0]!=[]:
        raise ValueError('initial reading or prefix')
    if any(type(q) is not list or len(q)>8 or any(type(t) is not int or not 0<=t<20
           for t in q) for q in x) or any(v not in (0,1) for v in y):
        raise ValueError('trace')
    belief=Belief()
    for word,answer in zip(x[1:],y[1:]):
        belief.observe(mask_answer(word),int(y[0])^int(answer))
    mu,cov,prior=belief.moments()
    K,B=gram()
    h=np.ascontiguousarray(K[:,BASE]@mu)
    truth=float(mu@B@mu)
    variance=float(np.sum(cov*B))
    rng=np.random.default_rng(62107)
    seeds=np.empty((8,6),np.int32)
    line=np.zeros(2048)
    for j in range(6):
        loss=K.diagonal()+2*line-2*(j+1)*h
        seeds[0,j]=loss.argmin()
        line+=K[seeds[0,j]]
    seeds[1]=BASE[np.argsort(-mu,kind='stable')[:6]]
    seeds[2:]=rng.choice(BASE,size=seeds[2:].shape,p=mu)
    answer=np.empty(6,np.int32)
    cost=np.empty(6,np.int64)
    engine().resolver_fit(ptr(K),ptr(h),ptr(seeds),len(seeds),ptr(answer),ptr(cost))
    projection=truth+K[answer[:,None],answer[None]].mean()-2*h[answer].mean()
    if min(variance,float(projection)) < -1.e-10:
        raise ValueError('invalid posterior loss')
    methods=[expand(int(i)) for i in answer]
    return methods,dict(**belief.work,posterior=prior,ideal_mse=max(0.,variance),
              excess=max(0.,float(projection)),actions=2*len(x)+sum(map(len,x)),
              starts=len(seeds),seeding=2048*6+42,coordinate_candidates=int(cost[0]),
              pair_candidates=int(cost[1]),changes=int(cost[2]),sweeps=int(cost[3]),
              pair_direct=int(cost[4]),pair_pruned=int(cost[1]-cost[4]),
              converged=bool(cost[5]),bound_setup=22*2048,
              fields=2*sum(map(len,x)),readings=len(x),resets=len(x))
