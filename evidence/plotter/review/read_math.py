"""Independent additive-action and prior-visit calculations for the tile editor."""
from functools import lru_cache
from hashlib import sha256
from itertools import permutations,product
import gzip
import json
import math
import numpy as np

START=806100
LAWS=('Keep','Flip','Recode','Paint','Toggle')
OPEN=[[k]*4 for k in (0,1)]
BUYERS=('plain','deck','pair','one','block')
SCRIPTS={2:'XAABABAYYYYYAXAAYBBXAYBXXYBBBAAX',3:'YBXXXAYBAAYAYXAXABBXXBBBAAABYXXB'}
BASIS=[0]*20+[1,2,3,3,4,4,4,5,2,2,2,2]
TAIL=[(11*j+3)%48 for j in range(32)]
BLOCKS=((1,20,21),(2,21,22),(3,22,24),(4,24,27),(5,27,32))


def check(ok,where):
    if not ok:
        raise ValueError(str(where))


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return sha256(x if type(x) is bytes else canonical(x)).hexdigest()


def read(root,stem,start=START):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check(canonical(rows)==raw and [(v['g'],v['k']) for v in rows]==list(
          product(range(start,start+8),LAWS)),('archive',stem))
    return rows


def rng(g):
    return np.random.Generator(np.random.PCG64(g))


def eligible(fee):
    check(set(fee)=={'cpu','wall','kib'} and type(fee['kib']) is int and fee['kib']>0 and
          all(math.isfinite(x) and x>=0 for x in fee.values()),'cost')
    return fee['cpu']<=5 and fee['kib']<=512*1024


def total(*fees):
    for f in fees:
        eligible(f)
    return dict(cpu=sum(f['cpu'] for f in fees),wall=sum(f['wall'] for f in fees),
                kib=max(f['kib'] for f in fees))


def device(g,k):
    check(k in LAWS,'mechanism')
    if k in LAWS[:2]:
        return [0,[]],int(k=='Flip')
    r=rng(g)
    p=(r.permutation(48)+1).tolist()
    return ([1,[]] if k=='Recode' else [LAWS.index(k)-1,p]),int(r.integers(2))


@lru_cache(maxsize=10)
def goals(g):
    r=rng(g+1000000)
    x=r.integers(48,size=(256,56))
    copy=r.random(x.shape)<.2
    lag=r.integers(1,8,size=x.shape)
    for j in range(1,56):
        rows=np.flatnonzero(copy[:,j]&(lag[:,j]<=j))
        x[rows,j]=x[rows,j-lag[rows,j]]
    return x


def valid(spec):
    mode,p=spec
    check(type(mode) is int and mode in range(4) and type(p) is list and
          all(type(v) is int for v in p) and sorted(p)==([] if mode<2 else list(range(1,49))),
          'layout syntax')


def signals(mode,steps):
    """The visit number includes the mark at the origin as visit zero."""
    row=np.cumsum(steps//7,axis=-1)%7
    col=np.cumsum(steps%7,axis=-1)%7
    pos=row*7+col
    n=steps.shape[-1]
    previous=np.concatenate([np.zeros((*steps.shape[:-1],1),int),pos[...,:-1]],axis=-1)
    counts=((pos[...,None]==previous[...,None,:])&np.tri(n,dtype=bool)).sum(-1)
    return ((counts>0) if mode==2 else counts%2).astype('u1')


def simulate(spec,words):
    valid(spec)
    x=np.asarray(words)
    check(x.ndim==2 and x.dtype.kind=='i' and 0<=x.min() and x.max()<48,'word')
    mode,p=spec
    if mode<2:
        gap=mode+1
        out=np.zeros_like(x,dtype='u1')
        out[:,gap:]=x[:,gap:]==x[:,:-gap]
        return out
    return signals(mode,np.asarray(p)[x])


def tape(spec,x):
    return simulate(spec,x[:2]).tolist()+(simulate(spec,x[2:]).tolist() if len(x)>2 else [])


def flat(rows):
    return np.fromiter((j for row in rows for j in row),dtype='u1')


def add(a,b):
    return 7*((a//7+b//7)%7)+(a+b)%7


def minus(a):
    return 7*((-(a//7))%7)+(-a)%7


def basis(x,y):
    return ((x//7)*(y%7)-(y//7)*(x%7))%7!=0


@lru_cache(maxsize=2048)
def conversion(x,y):
    """Map the ordinary coordinates in basis X,Y to the given displacement labels."""
    check(basis(x,y),'dependent')
    return tuple(7*((i*(x//7)+j*(y//7))%7)+(i*x+j*y)%7 for i,j in product(range(7),repeat=2))


def canonical_map(p):
    j=next(k for k,v in enumerate(p) if basis(p[0],v))
    table=conversion(p[0],p[j])
    return [table.index(v) for v in p]


def equivalent(s,t):
    return s[0]==t[0] and (s[0]<2 or canonical_map(s[1])==canonical_map(t[1]))


def separator(s,t):
    """Return a shortest prefix, or None for equal internal outputs on all scripts."""
    if min(s[0],t[0])<2:
        if s[0]==t[0]:
            return None
        if min(s[0],t[0])==0:
            return [0,0]
        p=s[1] if s[0]>=2 else t[1]
        return [0,p.index(minus(p[0]))]
    p,q=s[1],t[1]
    for i,a in enumerate(p):
        j=p.index(minus(a))
        if add(q[i],q[j]):
            return [i,j]
    if canonical_map(p)!=canonical_map(q):
        for i,j in product(range(48),repeat=2):
            k=add(p[i],p[j])
            if k and q[p.index(k)]!=add(q[i],q[j]):
                return [i,j,p.index(minus(k))]
        raise ValueError('additive alias')
    if s[0]!=t[0]:
        return [0,p.index(minus(p[0]))]*2
    return None


def witness(s,t):
    prefix=separator(s,t)
    check(equivalent(s,t)==(prefix is None),'equivalence')
    if prefix:
        w=[prefix+[0]*(32-len(prefix))]
        ix=np.flatnonzero(simulate(s,w)!=simulate(t,w))
        check(len(ix) and ix[0]==len(prefix)-1,'separating prefix')
    return prefix


def ambiguity(spec,x,goal):
    unseen=sorted(set(range(48))-set(flat(x)))
    record=dict(unseen=len(unseen),permutations=math.factorial(len(unseen)))
    if len(unseen)>1:
        i,j=unseen[:2]
        q=spec[1].copy()
        q[i],q[j]=q[j],q[i]
        other=[spec[0],q]
        check(tape(spec,x)==tape(other,x),'paid collision')
        sep=witness(spec,other)
        check(bool(sep),'non-alias')
        affects=(simulate(spec,goal)!=simulate(other,goal))
        record.update(swap=[i,j],separator=sep,changed=int(affects.sum()),
                      scripts=int(affects.any(1).sum()))
    return record


def open_mode(y):
    h=y[0][0]
    first=tuple(v^h for v in y[0])
    check(y[1]==y[0],'matching openings')
    return {(0,1,1,1):0,(0,0,1,1):1,(0,0,0,0):-1}[first],h


def line_choice(y):
    return next((key for key,u,v in BLOCKS if not any(y[u:v])),6)


def pair_word(mode,key,a,b):
    code={'X':0,'Y':key,'A':a,'B':b}
    return [code[t] for t in SCRIPTS[mode]]


@lru_cache(maxsize=2)
def index(mode):
    pairs=np.array(list(permutations(sorted(set(range(1,49))-{7,1}),2)))
    matrix=np.column_stack([np.full(2070,7),np.ones(2070,int),pairs])
    steps=matrix[:,['XYAB'.index(t) for t in SCRIPTS[mode]]]
    flags=signals(mode,steps)
    entries={int.from_bytes(bits.tobytes(),'big'):pair for bits,pair in
             zip(np.packbits(flags,axis=1),pairs.tolist(),strict=True)}
    check(len(entries)==2070,'two-key collision')
    return entries,sha(sorted(entries.items()))
