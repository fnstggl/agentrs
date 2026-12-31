"""Bounded sparse pair programs, simulations and deployment lowering."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
from itertools import combinations
import numpy as np
from bookflow.compile import Emitter
from .compile import WINDOW
from .port import valid
from .records import require,CACHE,digest


EDGE=np.array([[0,0,0]]+[[m,u,v] for u,v in combinations(range(6),2) for m in (1,2)],np.int8)
PAIRS=np.array([[i,j]for i,j in combinations(range(1,31),2)if (i-1)//2!=(j-1)//2],np.int8)
SINGLES=np.column_stack([np.arange(31),np.zeros(31)]).astype(np.int8)


def check(a):
    require(a.dtype.kind=='i' and a.shape[-1]==2 and (a>=0).all() and (a<=30).all(),'contact')
    u,v=a[...,0],a[...,1]
    require(((v==0)|((u>0)&(v>u)&((u-1)//2!=(v-1)//2))).all(),'distinct edges')


@lru_cache(None)
def kernel():
    fn=CDLL(str(CACHE/'contact.so')).contacts
    fn.argtypes=[c_int]*4+[c_void_p]*4
    fn.restype=None
    return fn


def simulate(tables,edits,words):
    check(edits)
    b,n,_=edits.shape
    require(1<=b<=100 and 1<=n<=1000 and tables.dtype.kind=='i' and
            tables.shape in ((b,n,6,7),(b,1,6,7)) and
            (tables>=-1).all() and (tables<=1).all(),'tables')
    require(words.dtype.kind=='i' and words.ndim==3 and words.shape[0]==b and
            1<=words.shape[1]<=256 and words.shape[2] in (6,9,12) and
            (words>=0).all() and (words[:,:,:-1]<8).all() and (words[:,:,-1]<13).all(),'orders')
    t=np.zeros((b,n,6,8),np.int8)
    t[:,:,:,1:]=tables
    links=np.ascontiguousarray(EDGE[edits],np.int8)
    x=np.ascontiguousarray(words,np.int8)
    z=np.empty((b,n,x.shape[1]),np.int8)
    kernel()(b,n,x.shape[1],x.shape[2],t.ctypes.data,links.ctypes.data,x.ctypes.data,z.ctypes.data)
    return z


def emit(spec):
    links,rows=spec
    valid([0,rows])
    require(type(links) is list and len(links)==2 and all(type(i) is int for i in links),'links')
    check(np.array(links))
    return lower(spec)


def lower(spec):
    links,rows=spec
    valid([0,rows])
    require(type(links) is list and 0<=len(links)<=15 and
            all(type(i) is int and 0<=i<=30 for i in links) and
            len({(i-1)//2 for i in links if i})==sum(i!=0 for i in links),'dependency set')
    e=Emitter()
    x=e.node('input')
    cmd=e.gather(x,[i%8 for i in range(104)])
    window=e.gather(x,[13*(i//8) for i in range(104)])
    one=e.literal(1)
    zero=e.literal(0)
    sites=[e.cell(2*j) for j in range(6)]
    holds={}
    rules=EDGE[links].tolist()
    for m,i,j in rules:
        if m==2:
            for k in (i,j):
                if k not in holds:
                    holds[k]=e.cell()
    old=[e.read(k)for k in sites]
    proposal=[]
    for j,row in enumerate(rows):
        step=e.gather(cmd,[1]+[t+1 for t in row])
        if j in holds:
            step=e.choose(e.eq(e.read(holds[j]),one),one,step)
        proposal.append(e.gather(e.add(old[j],step),[(k-1)%13 for k in range(15)]))
    cancels={}
    stops={}
    for m,i,j in rules:
        if m:
            contact=e.eq(proposal[i],proposal[j])
            targets=cancels if m==1 else stops
            for k in (i,j):
                targets[k]=e.choose(contact,one,targets.get(k,zero))
    result=zero
    for i,p in enumerate(proposal):
        if i in cancels:
            p=e.choose(e.eq(cancels[i],one),old[i],p)
        if i in holds:
            cell=holds[i]
            e.write(cell,e.choose(e.eq(e.read(cell),one),zero,stops[i]))
        e.write(sites[i],p)
        result=e.add(result,e.gather(e.add(p,window),WINDOW))
    vm=e.finish(result)
    raw=vm.dump()
    return dict(spec=spec,raw=raw,sha=digest(raw.encode()),bytes=len(raw),nodes=len(vm.ops),
                cells=len(vm.initial),charge=len(vm.ops)+sum(len(v[2])for v in vm.ops if v[0]=='gather'))
