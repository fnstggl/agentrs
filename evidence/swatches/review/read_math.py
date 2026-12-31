"""Independent six-bit dynamics, frame changes and structural equivalence."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
import gzip
import json
import math
import numpy as np

START=825600
LAWS=('Keep','Flip','Recode','Anchor','Consensus')
BUYERS=('plain','deck','star','spread','chain','balanced','active')
N=64
KEYS=list(range(64))
OPEN=[[j]*32 for j in (0,1)]
WEIGHT=np.array(list(map(int.bit_count,KEYS)),dtype='u1')
DISTANCE=WEIGHT[np.bitwise_xor.outer(KEYS,KEYS)]
NEAR=DISTANCE<=2
# Swap the added parity coordinate with coordinate j, then drop coordinate 6.
FRAMES=np.asarray([[v^((((v.bit_count()^(v>>j))&1)<<j) if j<6 else 0)
                    for v in KEYS] for j in range(7)],dtype='u1')


def check(ok,why):
    if not ok:
        raise ValueError(str(why))


def pack(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sig(x):
    return sha256(x if isinstance(x,bytes) else pack(x)).hexdigest()


def read(root,name,start=START):
    data=gzip.decompress((root/(name+'.json.gz')).read_bytes())
    items=json.loads(data)
    check(pack(items)==data and [(u['g'],u['k']) for u in items]==list(
          product(range(start,start+8),LAWS)),name)
    return items


def eligible(cost):
    check(set(cost)=={'cpu','kib','wall'} and type(cost['kib']) is int and cost['kib']>0
          and all(math.isfinite(q) and q>=0 for q in cost.values()),'cost')
    return cost['cpu']<=5 and cost['kib']<=524288


def total(*costs):
    for c in costs:
        eligible(c)
    return dict(cpu=sum(c['cpu'] for c in costs),wall=sum(c['wall'] for c in costs),
                kib=max(c['kib'] for c in costs))


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def device(g,k):
    if k in LAWS[:2]:
        return [0,[]],int(k=='Flip')
    r=rng(g)
    p=r.permutation(64).tolist()
    return [LAWS.index(k)-1,[] if k=='Recode' else p],int(r.integers(2))


@lru_cache(maxsize=8)
def goals(g):
    r=rng(g+1000000)
    x=r.integers(64,size=(256,56))
    keep=r.random(x.shape)<.30
    jumps=r.integers(1,7,size=x.shape)
    for i in range(1,56):
        use=np.flatnonzero(keep[:,i]&(jumps[:,i]<=i))
        x[use,i]=x[use,i-jumps[use,i]]
    return x


def valid(spec):
    mode,p=spec
    check(type(mode) is int and mode in range(4) and type(p) is list and
          all(type(v) is int for v in p) and sorted(p)==([] if mode<2 else KEYS),'features')


def signals(mode,features):
    # The previous and present swatches override precisely the bits on
    # which both differ from the current representative.
    z=np.moveaxis(features,-1,0)
    answers=np.zeros(z.shape,dtype='u1')
    old=z[0]
    for j in range(1,len(z)):
        mismatch=old^z[j]
        hit=WEIGHT[mismatch]<=2
        answers[j]=hit
        if mode==3:
            old=old^((old^z[j-1])&mismatch)
        old=np.where(hit,old,z[j])
    return np.moveaxis(answers,0,-1).copy()


def simulate(spec,x):
    valid(spec)
    mode,p=spec
    words=np.asarray(x)
    check(words.ndim==2 and words.dtype.kind in 'iu' and 0<=words.min() and words.max()<64,'inputs')
    if mode>=2:
        return signals(mode,np.asarray(p,dtype='u1')[words])
    f=np.zeros_like(words,dtype='u1')
    k=mode+1
    f[:,k:]=words[:,k:]==words[:,:-k]
    return f


def matrix(spec):
    mode,p=spec
    values=DISTANCE[np.ix_(p,p)]
    return values if mode==3 else values<=2


def contrast(a,b):
    """Shortest unsigned counterexample. All structural pair graphs are checked first."""
    x,p=a
    y,q=b
    if min(x,y)<2:
        if x==y:
            return None
        if min(x,y)==0 and max(x,y)>=2:
            features=p or q
            return [0,features.index(features[0]^1)]
        return [0,0]
    left=NEAR[np.ix_(p,p)]
    right=NEAR[np.ix_(q,q)]
    if (left!=right).any():
        return np.argwhere(left!=right)[0].tolist()
    if x==y and (x==2 or np.array_equal(matrix(a),matrix(b))):
        return None
    # All first neighborhoods correspond in the lifted graph. The third
    # contact can now lead to two different representatives.
    side=np.flatnonzero(left[0])
    v,w=np.meshgrid(side,side)
    def fourth(mode,p):
        a=np.asarray(p,dtype='u1')
        old=a[0]
        if mode==3:
            old=old^((old^a[v])&(old^a[w]))
        return NEAR[np.asarray(old)[...,None],a]
    i,j,k=np.argwhere(fourth(x,p)!=fourth(y,q))[0]
    return [0,int(v[i,j]),int(w[i,j]),int(k)]


def witness(a,b):
    w=contrast(a,b)
    if w:
        script=[w+[0]*(32-len(w))]
        ix=np.flatnonzero(simulate(a,script)!=simulate(b,script))
        check(len(ix)>0 and ix[0]==len(w)-1,'conflict')
    return w
