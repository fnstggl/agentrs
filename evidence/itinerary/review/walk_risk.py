"""Genie upper bounds for synthetic independent random-function schedules."""
from collections import Counter
from itertools import product
from math import log, sqrt
import json
import numpy as np

if __package__:
    from . import walk_certificate as cert
else:
    import walk_certificate as cert


BUDGETS=(13,14,29,30)
SEED=115029307
LAYOUTS=32768
FUNCTIONS=np.array(cert.T,dtype='u1')
RANK=np.array([len(set(row)) for row in cert.T],dtype='u1')
TRANS=cert.transition()
ID=cert.T.index(cert.ID)


def height(k):
    return sum(max(Counter(a).values()) for a in product(range(4),repeat=k))/4**k


def prefix_image(pages,suffix):
    # Read a fixed tail of 17 symbols in order on every random page.
    w=np.full(pages.shape[:-1],ID,dtype='u1')
    for j,i in enumerate(suffix.T):
        f=pages[np.arange(len(pages)),:,:,i]
        w=TRANS[f,w]
        if j==8:
            w8=np.full_like(w,ID)
        elif j>8:
            w8=TRANS[f,w8]
    return w,w8


def schedule(maps,roots,carry):
    # For each of six candidate first fields. Returns both final answers
    # with the offset already removed.
    starts=roots[:,:,0 if carry else -1,None]
    a,b=starts,(starts+1)%4
    for pages in (range(maps.shape[2]) if carry else [-1]):
        phi=maps[:,:,pages]
        a=FUNCTIONS[phi,a]
        b=FUNCTIONS[phi,b]
    return a,b


def partition(u,v):
    different=np.zeros((len(u),6,6),bool)
    for i,(a,b) in enumerate(zip(u.transpose(1,0,2),v.transpose(1,0,2)),1):
        code=4*a+b
        different|=code[:,:,None]!=code[:,None,:]
        if i in BUDGETS:
            yield i,~different


def average(equiv,fresh,lookup):
    size=equiv.sum(2)
    # Average over six equally likely true letters, dividing once by
    # the fiber size where an aggregate is counted once per fiber.
    matches=np.stack([(equiv&(fresh[:,None,:]==j)).sum(2) for j in range(4)])
    return dict(first_known=(size==1).mean(),first_options=size.mean()/6,
                first_exact=(1/size).mean(),first_unseen=(size==6).mean(),
                perm_quality=(lookup[size]/size).mean(),
                arbitrary_quality=(matches.max(0)/size).mean(),
                both_quality=((lookup[size]+matches.max(0))/(2*size)).mean())


def sample(rng,b,lookup):
    # The same hidden tail on all paid trials and the fresh test.
    tail=rng.integers(6,size=(b,17),dtype='u1')
    p=rng.integers(256,size=(b,30,2,6),dtype='u1')
    roots=rng.integers(4,size=p.shape[:3],dtype='u1')
    fresh=rng.integers(256,size=(b,1,4,6),dtype='u1')
    starts=rng.integers(4,size=fresh.shape[:3],dtype='u1')
    w,w8=prefix_image(p,tail)
    w_goal,_=prefix_image(fresh,tail)
    rank=RANK[w8[:,:,-1]]
    powers=np.cumprod(rank.astype(float)**2,axis=1)
    census={}
    for n in BUDGETS:
        census[f'last8_bound_{n}']=np.minimum(powers[:,n-1]/6**10,1.).mean()
    census['constant_suffix17']=(RANK[w[:,:,-1]]==1).mean()
    census['constant_suffix8']=(rank==1).mean()
    allmaps=TRANS[w[:,:,:,None],p]
    allgoal=TRANS[w_goal[:,:,:,None],fresh]
    for carry in (False,True):
        name='thread' if carry else 'restart'
        peaks=schedule(allgoal,starts,carry)[0][:,0,:]
        a,b=schedule(allmaps,roots,carry)
        for n,aliases in partition(a,b):
            metrics=average(aliases,peaks,lookup)
            for k,val in metrics.items():
                census[f'{name}_{n}_{k}']=val
    return census


def run():
    rng=np.random.default_rng(SEED)
    lookup=np.array([0]+[height(k) for k in range(1,7)])
    n=256
    steps=LAYOUTS//n
    vals=Counter()
    for _ in range(steps):
        vals.update(sample(rng,n,lookup))
    # All quantities are averages of independent [0,1] variables per
    # complete layout. Dependence across columns is immaterial.
    eps=sqrt(log(2*len(vals)/.05)/(2*LAYOUTS))
    return dict(layouts=LAYOUTS,seed=SEED,independent_layout_95_halfwidth=eps,
                expected_heights=lookup[1:].tolist(),
                means={k:float(v/steps) for k,v in vals.items()})


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
