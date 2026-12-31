"""State updates, public observations and independent device reconstruction."""
from hashlib import sha256
from itertools import combinations, product
import gzip
import json
import numpy as np

START=946500
LAWS=('Keep','Flip','Stripe','Recent','Agreement')
BUYERS=('plain','sweep','active')
OPEN=[[1]*12,[3]*12]
PAIRS=list(combinations(range(10),2))


def check(ok,why):
    if not ok:
        raise ValueError(str(why))


def pack(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sig(v):
    return sha256(v if isinstance(v,bytes) else pack(v)).hexdigest()


def read(root,stem,start=START):
    raw=gzip.decompress((root/(stem+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    check(pack(rows)==raw and [(r['g'],r['k']) for r in rows]==list(
          product(range(start,start+8),LAWS)),('archive',stem))
    return rows


def eligible(z):
    check(set(z)=={'cpu','wall','kib'} and type(z['kib']) is int and z['kib']>0 and
          all(np.isfinite(q) and q>=0 for q in z.values()),'meter')
    return z['cpu']<=5 and z['kib']<=524288


def total(*z):
    for a in z:
        eligible(a)
    return dict(cpu=sum(e['cpu'] for e in z),wall=sum(e['wall'] for e in z),
                kib=max(e['kib'] for e in z))


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def source(g,k):
    check(k in LAWS and START<=g<START+8,'source')
    r=rng(g)
    p=r.permutation(10).tolist()
    j=int(r.integers(10))
    h=1-2*int(r.integers(2))
    i=LAWS.index(k)
    if i<3:
        return [j if i==2 else 10,[]],(1-2*i if i<2 else h)
    return [-1,[[p[p.index(a)-1],p[(p.index(a)+1)%10],i-2] for a in range(10)]],h


def valid(spec):
    check(type(spec) is list and len(spec)==2,'syntax')
    key,rows=spec
    check(type(key) is int and type(rows) is list,'layout')
    if key!=-1:
        check(0<=key<=10 and not rows,'control')
        return
    check(len(rows)==10,'positions')
    for j,row in enumerate(rows):
        check(type(row) is list and len(row)==3 and all(type(z) is int for z in row),'slot')
        a,b,c=row
        check(0<=a<10 and 0<=b<10 and len({j,a,b})==3 and abs(c)<=4,'mode')


def signal(code,a,b,v,t,idx):
    left=v[idx,a]
    right=v[idx,b]
    mode=abs(code)
    recent=np.where(t[idx,a]>t[idx,b],left,right)
    return np.sign(code)*np.select((mode==1,mode==2,mode==3,mode==4),
                                    (recent,left*right,left,right),default=0)


def trajectory(spec,x,h=1,y=None,u=None):
    """Supply either exogenous responses or uniforms. Emit before any current write."""
    valid(spec)
    a=np.asarray(x)
    check(a.ndim==2 and a.dtype.kind=='i' and np.all((0<=a)&(a<20)),'input')
    check((y is None)!=(u is None) and h in (1,-1),'experiment')
    if y is None:
        u=np.asarray(u)
        check(u.shape==a.shape and np.all((u>=0)&(u<1)),'noise')
        y=np.empty_like(a,dtype=np.int16)
    else:
        y=np.asarray(y)
        check(y.shape==a.shape and y.dtype.kind=='i' and np.all(abs(y)==1),'responses')
    idx=np.arange(len(a))
    z=np.empty_like(a,dtype=np.int16)
    t=np.zeros((len(a),10),dtype=np.int16)
    v=np.zeros_like(t)
    key,rows=spec
    modes=np.asarray(rows)
    for j,token in enumerate(a.T):
        site=token//2
        if rows:
            left,right,code=modes[site].T
            value=signal(code,left,right,v,t,idx)
        else:
            value=1-2*(site==key)
        z[:,j]=h*value*(2*(token%2)-1)
        if u is not None:
            y[:,j]=2*(4*u[:,j]<2+z[:,j])-1
        t[idx,site]=j+1
        v[idx,site]=y[:,j]
    return y,z


def goals(g,k):
    r=rng(g+200000)
    x=r.integers(20,size=(256,24))
    y,z=trajectory(*source_args(g,k,x),u=r.random(x.shape))
    return x,y,z


def source_args(g,k,x):
    spec,h=source(g,k)
    return spec,x,h


def scalar(spec,x,y):
    """Direct history search for an audit separate from the array recurrence."""
    key,rows=spec
    memory={}
    ans=[]
    for j,(t,b) in enumerate(zip(x,y,strict=True)):
        site=t//2
        z=-1 if site==key else 1
        if rows:
            l,r,c=rows[site]
            left=memory.get(l,(-1,0))
            right=memory.get(r,(-1,0))
            z=[0,max(left,right)[1],left[1]*right[1],left[1],right[1]][abs(c)]
            if c<0:
                z=-z
        ans.append(z*(1 if t%2 else -1))
        memory[site]=j,b
    return ans
