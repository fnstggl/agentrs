"""Moment forecasts and structural compression using only permitted counts."""
from functools import lru_cache
from random import Random
from itertools import permutations
import numpy as np
from .indicator import check,normalize,ridge,round_count

TRIPLES=tuple(permutations(range(12),3))
A,B,C=np.asarray(TRIPLES).T
KINDS=('plain','select','store')
SPEC=tuple([('plain',j,(j+1)%12,(j+2)%12) for j in range(12)]+
           [(law,*x) for law in KINDS[1:] for x in TRIPLES])
NOISE=.05


def words(seed,n,size):
    r=Random(seed)
    return tuple(tuple(r.randrange(4096) for _ in range(size)) for _ in range(n))


def signals(seq):
    x=np.array(seq,np.uint16)
    check(x.ndim==2 and x.shape[1] and x.max()<4096)
    ticks=(x[:,:,None]>>np.arange(12,dtype=np.uint16))&1
    flags=ticks[:,-1].astype(np.uint8)
    current=flags[:,A]
    select=np.where(flags[:,B],current,flags[:,C])
    # Position of the last pulse per enable channel, with an initial
    # zero sample for the case in which it never fires.
    last=(ticks*np.arange(1,x.shape[1]+1)[None,:,None]).max(axis=1)
    tape=np.column_stack([np.zeros(len(x),np.uint16),x])
    value=tape[np.arange(len(x))[:,None],last]
    stored=((value[:,B]>>A)&flags[:,C]).astype(np.uint8)
    return flags,select,stored


def design(seq):
    return np.column_stack(signals(seq)).astype(float)


def feature_ids(terms):
    lookup=ids()
    return [a if kind=='plain' else lookup[kind,a,b,c] for kind,a,b,c in terms]


@lru_cache(maxsize=1)
def ids():
    return {v:j for j,v in enumerate(SPEC)}


def moments(seq):
    flags,select,store=signals(seq)
    # For M binary indicator functions sampled without replacement from
    # N, the covariance of their sum is M*(N-M)/(N-1) times population
    # covariance. The plain dictionary has 110 copies of each flag.
    n=len(TRIPLES)
    factor=(8*(n-8)/(n-1))**.5
    result=[]
    for matrix in (flags,select,store):
        m=matrix.mean(axis=1)
        z=(matrix-m[:,None])*(factor/(matrix.shape[1]**.5))
        result.append((m*8,z))
    return result


@lru_cache(maxsize=1)
def proxy():
    seq=words(847121,256,8)
    return moments(seq),design(seq)


class Forecast:
    """Mixture of three approximate laws conditioned only on paid data."""
    def __init__(self,rows):
        y,self.flip=normalize(rows)
        self.paid=list(rows)
        last={}
        dynamic=any(last.setdefault(w[-1],v)!=v for w,v in rows)
        stats=[]
        log=[]
        for j,(m,z) in enumerate(moments([w for w,_ in rows])):
            k=z@z.T+NOISE*np.eye(len(y))
            right=y-m
            inv=np.linalg.inv(k)
            beta=inv@right
            log.append(-.5*(right@beta+np.linalg.slogdet(k)[1]) if not dynamic or j==2 else -np.inf)
            stats.append((z,inv,beta))
        self.stats=stats
        e=np.exp(log-np.max(log))
        self.p=e/e.sum()
        check(np.isfinite(self.p).all())

    def conditional(self,mats):
        for weight,(m,z),(u,inv,beta) in zip(self.p,mats,self.stats,strict=True):
            k=z@u.T
            yield weight,m+k@beta,z,k,inv

    def mean(self,mats):
        return sum(p*y for p,y,*_ in self.conditional(mats))

    def choose(self,options,integrated):
        mats=moments(options)
        n=len(options)
        second=np.zeros(n)
        mean=np.zeros(n)
        if integrated:
            context=proxy()[0]
            future=np.zeros(256)
            cross=np.zeros((256,n))
        for j,(p,y,z,k,inv) in enumerate(self.conditional(mats)):
            if not p:
                continue
            mean+=p*y
            second+=p*(y*y+(z*z).sum(axis=1)-((k@inv)*k).sum(axis=1))
            if integrated:
                z0,inv,beta=self.stats[j]
                m1,z1=context[j]
                k1=z1@z0.T
                y1=m1+k1@beta
                future+=p*y1
                cross+=p*(np.outer(y1,y)+z1@z.T-(k1@inv)@k.T)
        var=np.maximum(second-mean*mean,0.)
        if integrated:
            cov=cross-np.outer(future,mean)
            gain=(cov*cov).mean(axis=0)/(var+NOISE)
        else:
            gain=var
        idx=int(gain.argmax())
        return idx,dict(law=self.p.tolist(),count=float(8-mean[idx] if self.flip else mean[idx]),
                        variance=float(var[idx]),value=float(gain[idx]),
                        runner=float(np.partition(gain,-2)[-2]))


def project(rows):
    """Propose the feature best aligned with residual proxy errors."""
    post=Forecast(rows)
    context,features=proxy()
    expected=post.mean(context)
    centered=features-features.mean(axis=0)
    scale=np.sqrt(np.square(centered).sum(axis=0)).clip(1e-10)
    norm=centered/scale
    x=design([w for w,_ in rows])
    y,_=normalize(rows)
    residual=expected-expected.mean()
    order=[]
    for _ in range(16):
        # Signed weights are admitted under the common calibrated head.
        score=np.abs(residual@norm)
        score[order]=-np.inf
        order.append(int(score.argmax()))
        weight=ridge(x[:,order],y)
        residual=expected-features[:,order]@weight
    return order,post
