"""Value of all flag choices for the selected orders and two-vote certification."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import math
import sys
import numpy as np
if __package__:
    from . import geometry_read as g
else:
    import geometry_read as g
b=g.b
m=b.m
check=m.check


@lru_cache(None)
def patterns():
    codes=np.arange(1,1<<16)
    bits=((codes[:,None]>>np.arange(16))&1).astype(float)
    used=8-((bits[:,::-2]+bits[:,-2::-2])==0).cumprod(1).sum(1)
    offered=used+(bits[:,::2]!=bits[:,1::2]).sum(1)
    allowed=bits[offered<=8]
    check(len(allowed)==2447,'patterns')
    return allowed


def flag_grid(order,mu,cov,base):
    sequence=np.array([1<<j for j in order])
    active=(b.INDEX[:,None]&sequence)>0
    coord=2*active.argmax(1)+(b.INDEX>=1024)
    check(coord.max()<=15,'format prior')
    transform=np.eye(16)[coord]
    d=cov@transform
    matrix=d.T@base@d
    h=patterns()
    values=np.sum((h@matrix)*h,1)
    fractions=h@(transform.T@mu)
    ok=(fractions>1e-13)&(fractions<1-1e-13)
    gains=np.divide(values,fractions*(1-fractions),where=ok,out=np.zeros(len(h)))
    return gains.max()


def check_design(x,y,event,core):
    joint,info=b.posterior(core,x,y)
    order=event['order']
    check(sorted(order)==list(range(10)),'order')
    w=event['word']
    check(list(dict.fromkeys(t>>1 for t in w))==order[:len(set(t>>1 for t in w))],'priority')
    g.close(info['mass'],[event['families'][k] for k in ('constant','single','choose','revise')])
    _,_,base=g.geometry()
    mass=joint.sum(1)
    pos=b.vote_row(tuple(w))
    p=pos@mass
    g.close(p,event['normalized'])
    g.close(1-p if y[0] else p,event['raw_probability'])
    cov=joint-np.outer(mass,mass)
    if 1e-13<p<1-1e-13:
        # Directly compare the two possible updated predictive means.
        diff=(joint@pos)/p-(joint@(1-pos))/(1-p)
        gain=p*(1-p)*float(diff@base@diff)
    else:
        gain=0
    g.close(gain,event['gain'])
    top=flag_grid(order,mass,cov,base)
    check(abs(gain-top)<1e-9,'order ranking')
    trials,scored,upgrades,masks=event['search']
    check(masks==2447 and trials in (405,449,493) and scored==trials*masks and
          0<=upgrades<trials,'search counts')
    return trials,scored,upgrades,abs(gain-top)


def check_orders(folder,core):
    tapes=m.archive(folder,'tapes','challenge')
    worst=0.
    total=Counter()
    for r in tapes:
        x,y=m.history(r,'challenge')
        events=r['data']['events']
        check(len(events)==32 and events[0]==dict(orient=True,prior=0,word=[],raw_probability=.5),
              'commission')
        terms=sum(map(len,x))
        repeated=len(x)-len(set(map(tuple,x)))
        work=Counter(updates=31,ordered_triples=31*2*120**3,deterministic=31*121,marginalizations=31,
                  contracted=31*2*120**3,kernel_products=62,tokens=terms,readings=32,resets=32,
                  actions=64+terms,fields=2*terms,repeated=repeated)
        for i,e in enumerate(events[1:],1):
            check(e['prior']==i and e['word']==x[i] and e['repeat']==(x[i] in x[:i]),'selected')
            trials,scored,upgrades,err=check_design(x[:i],y[:i],e,core)
            work.update(valued=scored,orders=trials,improvements=upgrades)
            worst=max(worst,err)
        check(work==r['data']['work'],'bill')
        total.update(work)
    return dict(raw=m.sha(tapes),max_gap=float(worst),checks=1240,flags=1240*2447,work=total)


@lru_cache(None)
def floor():
    # A lower bound indexed by size alone. Each step can use a different
    # type at the minimum feasible intersection. Check all dictionary pairs.
    gram=g.geometry()[0]
    low=np.ones((11,11))
    for i in range(11):
        for j in range(11):
            num,den=g.product_count(i,j,max(0,i+j-10),1)
            low[i,j]=2*num/den
    check(np.min(2*gram-low[g.SIZE[:,None],g.SIZE[None,:]])>=-1e-13,'cross lower bound')
    return low


def pair_optimum(h,source):
    gram=g.geometry()[0]
    linear=gram.diagonal()-12*h
    visited=0
    checked=set()
    for i,j in combinations(range(6),2):
        u,v=source[i],source[j]
        fixed=tuple(sorted(x for a,x in enumerate(source) if a not in (i,j)))
        if fixed in checked:
            continue
        checked.add(fixed)
        cost=linear+2*gram[list(fixed)].sum(0)
        old=cost[u]+cost[v]+2*gram[u,v]
        best=np.full(11,np.inf)
        np.minimum.at(best,g.SIZE,cost)
        stop=(best+floor()).min(1)
        candidates=np.flatnonzero(cost+stop[g.SIZE]<=old+1e-10)
        active=cost[candidates]
        value=active[:,None]+active[None,:]+2*gram[np.ix_(candidates,candidates)]
        check(value.min()>=old-2e-12,'pair optimality')
        visited+=math.comb(len(candidates)+1,2)
    return len(checked),visited


def check_projection(folder,core,buyer):
    rows=m.archive(folder,'tapes',buyer)
    fits=m.archive(folder,'challenge',buyer)
    work=Counter()
    for r,f in zip(rows,fits,strict=True):
        x,y=m.history(r,buyer)
        for n in (16,32):
            part=f['caps'][str(n)]
            if part['bill']['converged']:
                joint,_=b.posterior(core,x[:n],y[:n])
                h,_,_=g.risks(joint)
                count,spent=pair_optimum(h,g.ids(part['models']['challenge']))
                work.update(converged=1,swaps=15,pair_blocks=count,direct_pairs=spent)
    return dict(work=work,archive=m.sha(fits))


if __name__=='__main__':
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else Path('resolver')
    core=b.library(sys.argv[1])
    print(m.canonical(dict(orders=check_orders(folder,core),
      projection={q:check_projection(folder,core,q) for q in (*m.MAIN,'challenge')})).decode())
