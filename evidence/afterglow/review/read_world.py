"""Independent Afterglow arithmetic and public evidence utilities."""
import hashlib
import gzip
import json
import math
from pathlib import Path
import numpy as np

FIRST=1088600
KINDS=('Keep','Code','Route','Fade','Trail')
CASES=[(g,k) for g in range(FIRST,FIRST+8) for k in KINDS]
OPEN=[[31]*6,[31]*5+[1023]]
HERE=Path(__file__).resolve().parents[1]
D01=[0,[],[]]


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


def fields(s):
    require(type(s) is list and len(s)==3,'profile')
    mode,rows,sources=s
    require(type(mode) is int and mode in range(4))
    require(type(rows) is list and len(rows)==(0,1,8,8)[mode])
    require(type(sources) is list and len(sources)==(5 if mode==3 else 0))
    for i,k in enumerate(sources):
        require(type(k) is int and k!=i and 0<=k<5,'older source')
    for row in rows:
        require(type(row) is list and len(row)==(5 if mode==1 else 10))
        require(all(type(a) is int for a in row))
        require(sorted(row[:5])==list(range(5)) and all(a in (1,2,3) for a in row[5:]))
    if mode<2:
        rows=[(list(range(5)) if not mode else rows[0])+[4]*5]*8
    a=np.array(rows,dtype='i8')
    return a[:,:5],a[:,5:],np.array(sources,dtype='i8')


def world(g,k):
    if k in KINDS[:2]:
        return D01,(-1. if k=='Code' else 1.),0.
    mode=KINDS.index(k)-1
    rng=np.random.default_rng(g)
    rank=[rng.permutation(5).tolist() for _ in range(8)]
    rate=rng.integers(1,4,size=(8,5)).tolist()
    older=[int(rng.choice([a for a in range(5) if a!=b])) for b in range(5)]
    gain=float(rng.uniform(.85,1.15))*(1 if rng.integers(2)==0 else -1)
    bias=float(rng.uniform(-2,2))
    table=rank[:1] if mode==1 else [p+a for p,a in zip(rank,rate)]
    return [mode,table,older if mode==3 else []],gain,bias


def noise(g):
    return np.random.default_rng([926025,g]).normal(0,.8,(32,6))


def goals(g):
    r=np.random.default_rng([926026,g])
    return [r.integers(8192,size=(64,length)) for length in (12,16)]


def signal(s,commands):
    """Vectorized exact simultaneous steps. Return outputs and all post-drive states."""
    p,a,r=fields(s)
    x=np.asarray(commands)
    require(x.dtype.kind in 'iu' and x.ndim==2 and len(x) and 1<=x.shape[1]<=16)
    require(x.min()>=0 and x.max()<8192)
    u=np.zeros((len(x),5),dtype='i8')
    v=u.copy()
    outputs=[]
    states=[]
    mask=1<<np.arange(5)
    for w in x.astype('i8').T:
        index=w>>10
        b=(w[:,None]>>(p[index]+5))&1
        h=(u+v[:,r]+1)//2 if len(r) else u
        # Integer round-half-up as an increment from the current history.
        changed=h+((a[index]*(8*b-h)+2)//4)
        require(changed.min()>=0 and changed.max()<=8)
        v,u=u,changed
        outputs.append((u*((w[:,None]&mask)!=0)).sum(axis=1))
        states.append(np.hstack([u,v]) if len(r) else u)
    return np.stack(outputs,axis=1),np.stack(states,axis=1)


def scalar(s,word):
    """Equivalent recurrence as exact fraction rounding, one command at a time."""
    fields(s)
    mode,rows,source=s
    u=[0]*5
    v=[0]*5
    out=[]
    for w in word:
        require(type(w) is int and w in range(8192))
        drive,meter=divmod(w,32)
        preset,x=divmod(drive,32)
        row=(list(range(5)) if mode==0 else rows[0 if mode==1 else preset])
        nxt=[]
        for j in range(5):
            value=8*int(bool(x&(1<<row[j])))
            if mode>=2:
                history=u[j]
                if mode==3:
                    history=math.ceil((u[j]+v[source[j]])/2)
                value=math.floor(((4-row[5+j])*history+row[5+j]*value)/4+.5)
            nxt.append(value)
        v,u=u,nxt
        out.append(sum(t for i,t in enumerate(u) if meter&(1<<i)))
    return out


def pack(x):
    a=np.asarray(x)
    require(a.ndim==2 and a.dtype.kind in 'iu' and len(a) and a.min()>=0 and a.max()<8192)
    return np.stack((a>>5,256+(a&31)),axis=2).reshape(len(a),-1)


def ols(values,y):
    """Use exact integer normal-equation denominator, accurate float numerator."""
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
    weights=np.maximum(0.,8-err)/8
    strata=[math.fsum(w) for w in np.split(weights,[768])]
    return strata,int(np.count_nonzero(err<=1)),math.fsum(strata)/1792
