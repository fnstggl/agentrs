"""Domain-independent scalar DAGs. Leaves are input slots 0 through 7."""
import json
import numpy as np
from functools import lru_cache

OPS=range(6)
def calc(k,a,b):
    if k==0:return np.minimum(a,b)
    if k==1:return np.maximum(a,b)
    if k==2:return np.abs(a-b)
    if k==3:return np.minimum(255,a+b)
    if k==4:return np.maximum(0,a-b)
    if k==5:return (a+b)//2
    raise ValueError(k)

def join(k,a,b):
    if k!=4 and str(b)<str(a):a,b=b,a
    return k,a,b

def run(p,x):
    if type(p)==int:return x[:,p]
    k,a,b=p
    return calc(k,run(a,x),run(b,x))

def parts(p):
    if type(p)==int:return set()
    return {p}|parts(p[1])|parts(p[2])

def cost(p):return 0 if type(p)==int else 1+cost(p[1])+cost(p[2])

def replace(p,what,by):
    if p==what:return by
    if type(p)==int:return p
    k,a,b=p
    return join(k,replace(a,what,by),replace(b,what,by))

def emit(p,mode='live'):
    """Only score after the eighth event. All intermediate values stay bounded."""
    nodes=[]
    def put(*v):nodes.append(v);return len(nodes)-1
    x=put('input')
    inputs=[put('read',i) for i in range(7)]+[x]
    for i in range(7):put('write',i,inputs[i+1])
    if mode=='sham':put('constant',0)
    @lru_cache(None)
    def visit(q):
        if type(q)==int:return inputs[q]
        k,a,b=q
        i,j=visit(a),visit(b)
        if q==p and mode=='cut':return i
        if k in (3,5):
            f=[min(255,t) if k==3 else t//2 for t in range(511)]
            return put('gather',put('combine',i,j),f)
        s=put('combine',i,put('affine',j,-1,255))
        d=put('gather',s,[abs(t) if k==2 else max(0,t) for t in range(-255,256)])
        if k==0:return put('combine',i,put('affine',d,-1,0))
        if k==1:return put('combine',j,d)
        if k in (2,4):return d
        raise ValueError(k)
    out=visit(p)
    return json.dumps(dict(initial=[0]*7,nodes=nodes,out=out),separators=(',',':'))

def features(v,y):
    # Permutation invariant over paid rows. A candidate need not match
    # the answer if it can explain part of a parent computation.
    z=v.astype(np.float32)/255
    t=y.astype(np.float32)/255
    err=z-t
    exact=v==y
    m=lambda v:v.mean(1)
    sd=lambda v:v.std(1)
    dev=t-t.mean()
    def cor(a,b):
        return m((a-m(a)[:,None])*b)/(.001+sd(a)*b.std())
    same=np.ones(len(z),'f')
    columns=[m(z),sd(z),m(t[None,:])*same,sd(t[None,:])*same,
        m(exact),m(err>0),m(err<0),m(abs(err)),sd(err),m(err**2),
        m(z==0),m(z==1),m(exact&(z>0)&(z<1)),m(exact&(z==0)),m(exact&(z==1)),
        m((z<t)&(t<1)),m((z>t)&(t>0)),m(z+t>1),cor(z,dev),cor(abs(z-.5),dev),
        z.min(1),z.max(1),err.min(1),err.max(1),m((2*t-z>=0)&(2*t-z<=1)),
        m((z>=t)|(t+z<=1)),m(np.maximum(err,0)),m(np.maximum(-err,0)),
        m(t+z==1),m((v+y)%2==0),m((v%2)==0),m((z<.5)==(t<.5))]
    return np.stack(columns,1).astype('f')

class Model:
    def __init__(self,params):
        self.mu,self.sig,self.a,self.b,self.c,self.d=params
    def score(self,v,y):
        if self.mu is None:return -np.abs(v-y).mean(1)
        x=(features(v,y)-self.mu)/self.sig
        return (np.tanh(x@self.a+self.b)@self.c+self.d).ravel()
    @classmethod
    def load(cls,name='net.json'):
        if name is None:return cls([None]*6)
        return cls([np.array(k,'f') for k in json.load(open(name))['params']])
