"""Independent typed delay arithmetic for a three-slot backlog."""
from hashlib import sha256
from itertools import product
from math import prod
import gzip
import json
import numpy as np

START=963200
LAWS=('Keep','Flip','Stripe','Hold','Undo')
BUYERS=('plain','cover','repeat','active','corrected')
OPEN=[[1]*12,[0]*12]
HOLD=[[2,3,4],[1,2,3]]
UNDO=[[3,4,0],[1,2,3]]
READ=[2,1,1]
ZERO=[-1,[0]*14,[[0]*3,[0]*3],[0]*3]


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
    weights=[0,2]+np.array([-2,-1,1,2])[r.integers(4,size=12)].tolist()
    key=int(r.integers(1,14))
    h=1-2*int(r.integers(2))
    i=LAWS.index(k)
    if i<3:
        return [key if i==2 else 0,[],[],[]],(1-2*i if i<2 else h)
    return [-1,weights,HOLD if i==3 else UNDO,READ],h


def valid(spec):
    check(type(spec) is list and len(spec)==4,'syntax')
    key,loads,writes,readout=spec
    check(type(key) is int,'key')
    if key!=-1:
        check(0<=key<14 and loads==writes==readout==[],'constant')
        return
    def vector(z,n,lo,hi):
        return type(z) is list and len(z)==n and all(type(j) is int and lo<=j<=hi for j in z)
    check(vector(loads,14,-2,2) and type(writes) is list and len(writes)==2 and
          all(vector(row,3,0,4) for row in writes) and vector(readout,3,-4,4)
          and sum(map(abs,readout))<=4,'grammar')


def device(g,k,x,u):
    """Independent queue model restricted to the physical source laws."""
    spec,h=source(g,k)
    key,weights,_,_=spec
    words=np.asarray(x)
    check(words.shape==u.shape and words.dtype.kind=='i' and
          np.all((words>=0)&(words<28)),'requests')
    latest,mid,old=np.zeros((3,len(words)),dtype=np.int16)
    z=np.empty_like(words,dtype=np.int16)
    y=np.empty_like(z)
    for i,token in enumerate(words.T):
        j,d=token//2,token%2*2-1
        if weights:
            q=2*latest+mid+old
        else:
            q=np.where((key!=0)&(key==j),-5,5)
        z[:,i]=h*d*q
        yes=u[:,i]<(10+z[:,i])/20.
        y[:,i]=2*yes-1
        if weights:
            incoming=np.asarray(weights)[j]*d
            reject=(mid,old,0) if k=='Undo' else (latest,mid,old)
            latest,mid,old=(np.where(yes,a,b) for a,b in zip((incoming,latest,mid),reject))
    return y,z


def goals(g,k):
    r=rng(g+200000)
    x=r.integers(28,size=(256,24))
    return x,*device(g,k,x,r.random(x.shape))


def trajectory(spec,x,y):
    """Evaluate arbitrary delayed linear proposals against actual replies."""
    valid(spec)
    x,y=np.asarray(x),np.asarray(y)
    check(x.shape==y.shape and np.all(abs(y)==1) and np.all((0<=x)&(x<28)),'stream')
    key,loads,writes,readout=spec
    kind=x//2
    d=x%2*2-1
    if key>=0:
        return d*np.where((kind==key)&(key!=0),-5,5)
    routes=np.asarray(writes)
    coeff=np.asarray(readout)
    incoming=np.asarray(loads)[kind]*d
    state=np.zeros((len(x),5),dtype=np.int16)
    idx=np.arange(len(x))[:,None]
    ans=np.empty_like(x,dtype=np.int16)
    for j,token in enumerate(incoming.T):
        ans[:,j]=d[:,j]*(state[:,2:]@coeff)
        state[:,1]=token
        state[:,2:]=state[idx,routes[(y[:,j]+1)//2]]
    return ans


def scalar(spec,word,obs):
    key,values,rules,r=spec
    cells=[0,0,0]
    result=[]
    for t,reply in zip(word,obs,strict=True):
        j=t//2
        d=1 if t%2 else -1
        if values:
            result.append(sum(b*a for a,b in zip(cells,r))*d)
            inlets=[0,values[j]*d,*cells]
            cells=[inlets[q] for q in rules[int(reply>0)]]
        else:
            result.append(d*(-5 if j and j==key else 5))
    return result


def products(f,y):
    """Exact likelihood numerators for the permitted sign choices."""
    hist=np.bincount((np.asarray(f,dtype=int)*y+8).ravel(),minlength=17)
    return tuple(prod((10+s*(k-8))**int(v) for k,v in enumerate(hist)) for s in (1,-1))


def signature(spec,h):
    """Requested type-level coefficients of all response-conditioned impulses."""
    key,weights,write,read=spec
    if key>=0:
        return tuple((h*(-5 if key and key==j else 5),) for j in range(14))
    coeff=[]
    front=[tuple(int(a==1) for a in row) for row in write]
    for step in range(6):
        coeff.extend(sum(a*b for a,b in zip(state,read)) for state in front)
        front=[tuple(([0,0,*state])[a] for a in row) for state in front for row in write]
    return tuple(tuple(h*v*c for c in coeff) for v in weights)
