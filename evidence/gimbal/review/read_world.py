"""Independent signed-axis camera arithmetic and observation protocol."""
from functools import lru_cache
from itertools import permutations,product
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

FIRST=1101400
KINDS=('Still','Code','Bind','Frame','Clutch')
CASES=[(g,k)for g in range(FIRST,FIRST+8)for k in KINDS]
D01=[0,[],[],[]]
OPEN=[[0,1,2,3,4,5,6,8],[9,1,2,3,4,5,6,8]]
HERE=Path(__file__).resolve().parents[1]


def require(cond,why='readback mismatch'):
    if not cond:
        raise ValueError(why)


def binary(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(obj):
    return hashlib.sha256(obj if type(obj) is bytes else binary(obj)).hexdigest()


def archive(folder,stage):
    data=json.loads(gzip.decompress((folder/(stage+'.json.gz')).read_bytes()))
    require([(a['g'],a['k']) for a in data]==CASES,'membership')
    return data


def eligible(*bills):
    for b in bills:
        require(set(b)=={'cpu','wall','kib'} and type(b['kib']) is int and b['kib']>0)
        require(all(math.isfinite(b[k]) and b[k]>=0 for k in ('cpu','wall')))
    return sum(b['cpu'] for b in bills)<=5 and max(b['kib'] for b in bills)<=512*1024


def axes():
    """Encode each camera column as a signed one-based room axis."""
    for p in permutations((1,2,3)):
        odd=sum(p[i]>p[j] for j in range(3)for i in range(j))%2
        for signs in product([1,-1],repeat=3):
            if signs.count(-1)%2==odd:
                yield tuple(a*b for a,b in zip(p,signs))


def compose(left,right):
    return tuple((1 if t>0 else -1)*left[abs(t)-1]for t in right)


AXES=list(axes())
MUL=np.asarray([[AXES.index(compose(a,b))for b in AXES]for a in AXES],dtype='i8')
MATRIX=np.asarray([[[int(j==i)-int(j==-i)for j in a]for i in (1,2,3)]for a in AXES],dtype='i8')
PROJ=MATRIX.reshape(24,9)


def fields(s):
    require(type(s) is list and len(s)==4,'profile')
    mode,*binding=s
    require(type(mode) is int and mode in range(4))
    for j,v in enumerate(binding):
        require(type(v) is list and len(v)==(12 if mode>j else 0))
        require(all(type(i) is int and 0<=i<(2 if j else 24)for i in v))
    p,f,c=binding
    return tuple(np.array([0]+(row or default),dtype='i8')
                 for row,default in zip((p,f,c),(list(range(1,13)),[0]*12,[0]*12)))


def world(g,k):
    if k in KINDS[:2]:
        return D01,(-1. if k=='Code' else 1.),0.
    mode=KINDS.index(k)-1
    rng=np.random.default_rng(g)
    data=[rng.integers(n,size=12).tolist()for n in (24,2,2)]
    a=float(rng.uniform(.90,1.10))*(1-2*int(rng.integers(2)))
    b=float(rng.uniform(-.3,.3))
    return [mode]+data[:mode]+[[]for _ in range(3-mode)],a,b


def noise(g):
    return np.random.default_rng([944630,g]).normal(0,.32,(32,8))


def goals(g):
    r=np.random.default_rng([944631,g])
    return [r.integers(117,size=(64,length))for length in (12,16)]


def transition(s,before,t,key):
    p,f,c=fields(s)
    a=p[key]
    if s[0]<2:
        orient=np.where(key==0,before,a)
    else:
        orient=np.where(t^f[key],MUL[a,before],MUL[before,a])
    return orient,t^c[key]


def signal(s,commands):
    """Vectorized rotation using exact signed column composition."""
    p,f,c=fields(s)
    x=np.asarray(commands)
    require(x.dtype.kind in 'iu' and x.ndim==2 and len(x) and 1<=x.shape[1]<=16)
    require(x.min()>=0 and x.max()<117)
    u=np.zeros(len(x),dtype='i8')
    t=u.copy()
    outputs=[]
    states=[]
    for w in x.astype('i8').T:
        key,component=np.divmod(w,9)
        a=p[key]
        if s[0]<2:
            u=np.where(key==0,u,a)
        else:
            u=np.where(t^f[key],MUL[a,u],MUL[u,a])
        t=t^c[key]
        outputs.append(PROJ[u,component])
        states.append(np.stack((u,t),axis=1)if s[0]==3 else u[:,None])
    return np.stack(outputs,axis=1),np.stack(states,axis=1)


@lru_cache(None)
def matrices():
    """Alternative construction by integer Cartesian cross product."""
    library=[]
    for p in permutations(range(3)):
        for s in product((1,-1),repeat=3):
            a=np.eye(3,dtype='i8')[:,p]*s
            if np.array_equal(np.cross(a[:,0],a[:,1]),a[:,2]):
                library.append(a)
    return library


def scalar(s,word):
    fields(s)
    mode,p,f,c=s
    t=False
    u=np.eye(3,dtype='i8')
    out=[]
    for v in word:
        require(type(v) is int and v in range(117))
        key,z=divmod(v,9)
        if key:
            m=matrices()[p[key-1] if p else key]
            if mode<2:
                u=m
            elif bool(f[key-1])!=t:
                u=m@u
            else:
                u=u@m
            if c and c[key-1]:
                t=not t
        out.append(int(u.flat[z]))
    return out


def ols(values,y):
    """Exact integer normal-equation denominator, stable float numerator."""
    f=np.asarray(values).ravel().tolist()
    z=np.asarray(y).ravel().tolist()
    n=len(f)
    require(n>0 and n==len(z) and all(type(v) is int for v in f))
    require(all(math.isfinite(v) for v in z))
    total=sum(f)
    denom=n*sum(i*i for i in f)-total*total
    slope=math.fsum((n*i-total)*v for i,v in zip(f,z))/denom if denom else 0.
    bias=math.fsum(v-slope*i for i,v in zip(f,z))/n
    return [slope,bias]


def quality(values,target):
    err=np.abs(np.asarray(values,dtype='f8').ravel()-np.asarray(target,dtype='f8').ravel())
    require(len(err)==1792 and np.isfinite(err).all())
    weights=np.maximum(0.,2-err)/2
    strata=[math.fsum(w) for w in np.split(weights,[768])]
    return strata,int(np.count_nonzero(err<=.25)),math.fsum(strata)/1792
