"""Path enumeration and finite limits for a five-layer binary line."""
from functools import lru_cache
from itertools import product
from fractions import Fraction
import json
import hashlib
import gzip
import math
import numpy as np

START=692200
LAWS=('Keep','Invert','Rebind','Through','Staged')
OPEN=[[0]*8,[1<<i for i in range(8)]]
FULL=(1<<30)-1


def check(ok,label):
    if not ok:
        raise ValueError(str(label))


def dump(data):
    return json.dumps(data,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data if type(data) is bytes else dump(data)).hexdigest()


def read(root,stage):
    raw=gzip.decompress((root/(stage+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check(raw==dump(rows) and [(r['g'],r['k']) for r in rows]==list(
          product(range(START,START+8),LAWS)),('archive',stage))
    return rows


def eligible(cost):
    check(set(cost)=={'cpu','kib','wall'} and type(cost['kib']) is int and cost['kib']>0
          and all(math.isfinite(v) and v>=0 for v in cost.values()),'cost')
    return cost['cpu']<=5.0 and cost['kib']<=524288


def total(*fees):
    for row in fees:
        eligible(row)
    return dict(cpu=sum(r['cpu'] for r in fees),wall=sum(r['wall'] for r in fees),
                kib=max(r['kib'] for r in fees))


def draw(g,k):
    rng=np.random.Generator(np.random.PCG64(g))
    wiring=rng.permutation(30).tolist()
    replacement,polarity=int(rng.integers(1,30)),int(rng.integers(2))
    check(k in LAWS,'mechanism')
    if k in LAWS[:2]:
        return [0,[0]],int(k=='Invert')
    return ([0,[replacement]] if k=='Rebind' else [1+int(k=='Staged'),wiring]),polarity


def goals(g):
    rng=np.random.Generator(np.random.PCG64(g+1_000_000))
    frames=rng.integers(FULL+1,size=(256,16))
    changes=rng.random((128,15))
    for j,repeats in enumerate((changes<.4).T,1):
        frames[128:,j]=np.where(repeats,frames[128:,j-1],frames[128:,j])
    return frames


@lru_cache(maxsize=2048)
def routes(p):
    check(len(p)==30 and sorted(p)==list(range(30)) and all(type(i) is int for i in p),'wiring')
    paths=[]
    for start in range(3):
        for advance in product(range(2),repeat=5):
            bits=[]
            for i,direction in enumerate(advance):
                track=(start+sum(advance[:i]))%3
                bits.append(1<<p[6*i+2*track+direction])
            paths.append([sum(bits[:2]),sum(bits[2:])])
    return np.array(paths,dtype=np.int64).T


def delayed(x):
    return np.pad(x[:,:-1],((0,0),(1,0)))


def tree(data,x,prev):
    if type(data) is int:
        check(data in (0,1),'leaf')
        return np.full(x.shape,data,dtype=np.uint8)
    check(type(data) is list and len(data)==3 and type(data[0]) is int and 0<=data[0]<60,'node')
    j,a,b=data
    mask=(x if j<30 else prev)&(1<<(j%30))
    return np.where(mask!=0,tree(a,x,prev),tree(b,x,prev))


def uses_previous(spec):
    mode,code=spec
    if mode==4:
        return any(code[0]) and len(set(code[2]))>1
    if mode!=3:
        return mode==2
    def prior(v):
        return isinstance(v,list) and (v[0]>=30 or prior(v[1]) or prior(v[2]))
    return prior(code)


def feature(spec,words):
    mode,code=spec
    x=np.asarray(words)
    check(x.ndim==2 and x.dtype.kind=='i' and 0<=x.min() and x.max()<=FULL,'mask')
    check(type(mode) is int and mode in range(5),'program kind')
    if mode==0:
        check(type(code) is list and len(code)==1 and type(code[0]) is int and 0<=code[0]<30,'input')
        return np.asarray((x>>code[0])&1,dtype=np.uint8)
    if mode==3:
        return tree(code,x,delayed(x))
    if mode==4:
        a,b,cut=code
        check(len(a)==len(b)==30 and all(type(i) is int and i>=0 for i in a+b) and
              len(cut)==sum(a)+1 and all(type(i) is int for i in cut),'counts')
        def weighted(mask,w):
            acc=np.zeros_like(x,dtype=np.int64)
            for j,weight in enumerate(w):
                if weight:
                    acc+=weight*((mask>>j)&1)
            return acc
        previous=weighted(delayed(x),a)
        return (weighted(x,b)>=np.asarray(cut)[previous]).astype('u1')
    early,late=routes(tuple(code))
    y=np.zeros(x.shape,dtype=np.uint8)
    source=delayed(x) if mode==2 else x
    # Enumerate all 96 routes. A successful route opens its own prefix
    # and suffix and thus uses the same track at the time boundary.
    for a,b in zip(early,late):
        y|=((source&a)==a)&((x&b)==b)
    return y


def actual(g,k,words):
    spec,sign=draw(g,k)
    return feature(spec,words)^sign


def fit(bits,y):
    check(bits.shape==np.shape(y),'head size')
    return int(2*np.count_nonzero(bits!=y)>bits.size)


def floors(bits,truth):
    check(bits.shape==truth.shape and bits.max()<=1 and truth.max()<=1,'two by two')
    table=np.bincount((2*bits+truth).ravel(),minlength=4).reshape(2,2)
    collisions=int(table.min(axis=1).sum())
    flip_only=int(min(table.trace(),table.sum()-table.trace()))
    return collisions,flip_only


def instant_floor(x,truth):
    # Unrestricted deterministic function of the current mask on these goals.
    _,index=np.unique(x.ravel(),return_inverse=True)
    pos=np.bincount(index,weights=truth.ravel())
    neg=np.bincount(index)-pos
    return int(np.minimum(pos,neg).sum())


@lru_cache(maxsize=1)
def histogram_by_size():
    # Index edges canonically. At the split record sets of reachable
    # tracks (prefix) and tracks capable of finishing (suffix).
    prefix=np.arange(1<<12)
    suffix=np.arange(1<<18)<<12
    def histogram(masks,back):
        state=np.zeros(len(masks),dtype=np.uint8)
        for mid in range(3):
            for moves in product(range(2),repeat=3 if back else 2):
                j=mid if back else (mid-sum(moves))%3
                required=0
                for layer,step in enumerate(moves,2 if back else 0):
                    required|=1<<(layer*6+j*2+step)
                    j=(j+step)%3
                state|=(((masks&required)==required).astype('u1')<<mid)
        count=np.bitwise_count(masks)
        return np.bincount(8*count+state,minlength=(19 if back else 13)*8).reshape(-1,8)
    return histogram(prefix,False),histogram(suffix,True)


def population():
    a,b=[u.sum(axis=0).tolist() for u in histogram_by_size()]
    error=0
    den=16*(1<<12)
    for end,nb in enumerate(b):
        external=sum(num for begin,num in enumerate(a) if begin&end)
        for begin,na in enumerate(a):
            numerator=12*external+3*(1<<12)*int(bool(begin&end))
            error+=na*nb*min(numerator,den-numerator)
    lower=Fraction(error,den*(1<<30))
    return dict(prefix=a,suffix=b,error=[lower.numerator,lower.denominator],limit=float(1-lower))
