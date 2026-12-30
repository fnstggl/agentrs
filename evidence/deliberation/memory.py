"""A version space over hidden writes. Only words and outputs cross into this module."""
from pathlib import Path
from itertools import product
from functools import lru_cache
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program

D=10
X=np.arange(1<<D)
B=((X[:,None] >> np.arange(D))&1).astype(np.int8)
# Terms use only a clock and one selected register. No expression IDs in the interface.
def terms():
    for write,read in product(('x','s+x','s'),repeat=2):
        yield (write,read)

def evaluate(term,s,x):
    return x if term=='x' else s if term=='s' else s+x

def execute(body,address):
    a=np.asarray(address)
    n,t=a.shape
    s0=np.zeros(n,int)
    s1=s0
    out=[]
    for j,bit in enumerate(a.T):
        s=np.where(bit,s1,s0)
        out.append(np.broadcast_to(evaluate(body[1],s,j+1),(n,)))
        v=evaluate(body[0],s,j+1)
        s0,s1=np.where(bit,s0,v),np.where(bit,v,s1)
    return np.stack(out,1)

def fit(body,address,observations):
    y=execute(body,address)
    return 1 if (y*np.asarray(observations)).sum()>=0 else -1

@lru_cache(None)
def predictions(body,t):
    if not 1<=t<=10:
        raise ValueError('unsupported purchase')
    # Quotient only the exact label exchange symmetry of the two new cells.
    a=((np.arange(1<<(t-1))[:,None]*2 >> np.arange(t))&1).astype(np.int8)
    return a,execute(body,a)

def infer(body,w,y,sign):
    """Return every possible unobserved gate sequence, including ambiguous ties."""
    assert (w[0]==0 or len(set(w))==1) and len(w)==len(y)
    a,p=predictions(body,len(w))
    i=np.flatnonzero(np.all(p==np.asarray(y)*sign,axis=1))
    z=a[i]
    for j,x in enumerate(w):
        if x in w[:j]:
            z=z[z[:,j]==z[:,w.index(x)]]
    return z

def discover(tape):
    # Commissioning histories have a constant input. This identifies the
    # unpartitioned dynamics up to equivalent updates. Never consult source.
    possible=[]
    for body in terms():
        sign=fit(body,np.zeros_like([w for w,y in tape]),[y for w,y in tape])
        if all(len(infer(body,w,y,sign)) for w,y in tape):
            possible.append((body,sign))
    if not possible:
        raise ValueError('unsupported update')
    return possible

def apply(tree,x):
    if isinstance(tree,int):
        return np.full(np.shape(x),tree,dtype=np.int8)
    j,l,r=tree
    return np.where(B[x,j],apply(r,x),apply(l,x))

def branch(j,l,r):
    return l if l==r else (int(j),l,r)

def size(t):
    return 0 if isinstance(t,int) else 1+size(t[1])+size(t[2])

def compile_vm(body,t,sign,intervention='live'):
    nodes=[]
    def emit(*xs):
        nodes.append(list(xs))
        return len(nodes)-1
    row=emit('input')
    zero=emit('constant',0)
    one=emit('constant',1)
    tick=emit('combine',emit('read',0),one)
    emit('write',0,tick)
    tests={}
    cache={0:zero,1:one}
    def materialize(sub):
        if sub not in cache:
            j,l,r=sub
            if j not in tests:
                tests[j]=emit('compare',emit('gather',row,B[:,j].tolist()),one)
            cache[sub]=emit('select',tests[j],materialize(r),materialize(l))
        return cache[sub]
    addr=materialize(t)
    if intervention=='cut':
        addr=zero
    if intervention=='sham':
        emit('combine',addr,zero)
    c=emit('compare',addr,one)
    u=emit('read',1)
    v=emit('read',2)
    s=emit('select',c,v,u)
    values={'s':s,'x':tick,'s+x':emit('combine',s,tick)}
    new=values[body[0]]
    emit('write',1,emit('select',c,u,new))
    emit('write',2,emit('select',c,new,v))
    out=emit('affine',values[body[1]],int(sign),0)
    return Program(dict(nodes=nodes,initial=[0,0,0],out=out)).dump()

class Evidence:
    def __init__(self,tape):
        self.options=discover(tape)
        self.body,self.sign=self.options[0]
        self.known={0:0}
        self.relations=[]
        self.tape=[]
        for w,y in tape:
            self.observe(w,y)
    def observe(self,w,y):
        z=infer(self.body,w,y,self.sign)
        if not len(z):
            raise ValueError('no compatible history')
        if w[0]!=0:
            self.tape.append((w,y))
            return
        self.relations.append((w,z))
        self.tape.append((w,y))
        # Fixed point propagation. Only entailed branch assignments are training labels.
        changed=True
        while changed:
            changed=False
            for i,(x,h) in enumerate(self.relations):
                if len(h)==1 and i<len(self.relations)-1:
                    continue
                for j,q in enumerate(x):
                    if q in self.known:
                        h=h[h[:,j]==self.known[q]]
                if not len(h):
                    raise ValueError('contradictory branch')
                self.relations[i]=(x,h)
                for q,v,b in zip(x,h[0],(h==h[:1]).all(axis=0)):
                    if b and q not in self.known:
                        self.known[q]=int(v)
                        changed=True
    def labels(self):
        a=np.array(sorted(self.known),int)
        return a,np.array([self.known[i] for i in a],np.int8)
