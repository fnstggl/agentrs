"""Single-band practice via publicly measured count consequences only."""
from functools import lru_cache
import numpy as np
from lab.graph import check
from work.route import digest
from .model import counts

BATCH=32
PAIRS=12
FUTURE=32


def occupied(centers):
    return (np.abs(centers[:,:,None]-np.arange(12))<=1).reshape(len(centers),96)


@lru_cache(1)
def practice_prior():
    # One row per equally likely sequence of proposals. Clipped repeats
    # appear with the correct multiplicity, including at boundary columns.
    codes=np.arange(12*3**7)
    state=np.empty((len(codes),8),np.int8)
    state[:,0]=codes%12
    for k in range(1,8):
        codes=codes//(12 if k==1 else 3)
        state[:,k]=np.clip(state[:,k-1]+codes%3-1,0,11)
    return np.pad(occupied(state),((0,0),(0,1)))


def aliases(words):
    # The public practice instrument has two columns per position.
    return np.where(words==192,96,words//24*12+words%12).astype(np.int64)


def episode(h,j):
    # The private simulation does not index the solver's support.
    rng=np.random.default_rng([913416,h,j])
    centers=np.empty((BATCH,8),np.int16)
    centers[:,0]=rng.integers(12,size=BATCH)
    for k in range(1,8):
        centers[:,k]=np.clip(centers[:,k-1]+rng.integers(-1,2,size=BATCH),0,11)
    detector=rng.integers(2,size=BATCH)
    n=[2,4,6,8,4,6,4,8][j%8]
    words=rng.integers(192,size=(n,32))
    guards=int(rng.integers(n+1))
    words[:guards,1::2]=192
    choices=rng.integers(192,size=(PAIRS,2))
    separated=np.full((PAIRS,32),192)
    adjacent=separated.copy()
    separated[:,[0,2]]=choices
    adjacent[:,:2]=choices
    extra=rng.integers(192,size=(FUTURE,32))
    goals=np.vstack([separated,adjacent,extra])
    # Scalar readings, no true site estimates cross this boundary.
    design=np.vstack([words,goals])
    x,y=design//24,design%12
    material=np.repeat(centers,2,axis=1)
    measured=np.abs(material[:,(design//12)%16]-y)<=1
    measured&=x<8
    results=measured.sum(2)-detector[:,None]*(measured[:,:,1:]&measured[:,:,:-1]).sum(2)
    return words,results[:,:n],goals,results[:,n:]


def moments(words,readings):
    bank=practice_prior()
    dose,recovery=counts(bank,aliases(words))
    # Mixed-radix counts are only an index into consistent *practice*
    # explanations. It never appears in a deployed program.
    coeff=33**np.arange(len(words),dtype=np.int64)
    ids=(dose@coeff,recovery@coeff)
    mean=np.zeros((len(readings),96),dtype=np.float32)
    links=np.zeros((len(readings),96,96),dtype=np.float32)
    totals=[]
    cache={}
    for k,match in enumerate(readings@coeff):
        if match not in cache:
            a,b=[bank[values==match,:96].astype('f') for values in ids]
            n=len(a)+len(b)
            check(n>0)
            cache[match]=((a.sum(0)+b.sum(0))/n,(b.T@b)/n,n)
        mean[k],links[k],n=cache[match]
        totals.append(n)
    return mean,links,totals


def batch(h,j):
    w,r,q,y=episode(h,j)
    mean,links,n=moments(w,r)
    goals=np.broadcast_to(aliases(q),(BATCH,len(q),32)).copy()
    return (mean,links,goals,y.astype('f')),dict(n=len(w),bank=n,queries=BATCH*(len(w)+len(q)),
                 tape=digest(w.tobytes()+r.tobytes()),future=digest(q.tobytes()+y.tobytes()),
                 features=digest(mean.tobytes()+links.tobytes()))
