"""Emit the recurrent replacement for any discovered factorization."""
from itertools import combinations,product
import numpy as np
from lab.graph import Program
from discover import op,OPS,invent
from grow import fit,use

def graphs(templates):
    return [(m,f,s,left,tuple(j for j in range(4) if j not in left))
            for m,f,s in templates for left in combinations(range(4),2)]

def frozen():
    return graphs(product(OPS,('max','min','plus'),[False,True]))

def encode(x):
    assert x.shape[1]==4 and len(x)<=16 and x.min()>=0 and x.max()<=7
    return (x@np.array([1,8,64,512])).tolist()

def machine(program,labels=None,cut='none'):
    m,f,s,u,v=program
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    inp=add('input')
    zero=add('constant',0)
    x=[add('gather',inp,[(i//8**k)%8 for i in range(4096)]) for k in range(4)]
    first=add('compare',add('read',2),zero)
    add('write',2,add('constant',1))
    def tab(a,t):return add('gather',a,list(map(int,t)))
    def diff(a,b,k):return add('combine',a,add('affine',b,-1,k))
    def calc(kind,a,b,k):
        if kind=='plus':return add('combine',a,b)
        d=diff(a,b,k)
        if kind=='gap':return tab(d,abs(np.arange(2*k+1)-k))
        cond=add('compare',tab(d,np.arange(2*k+1)>k),zero)
        if kind=='min':return add('select',cond,a,b)
        if kind=='max':return add('select',cond,b,a)
        raise ValueError(kind)
    upper=14 if m=='plus' else 7
    lim=upper**(1+int(s))
    sums=[]
    for c,(i,j) in enumerate((u,v)):
        local=calc(m,x[i],x[j],7)
        if s:local=tab(local,np.arange(upper+1)**2)
        past=add('read',c)
        add('combine',zero,zero if cut=='sham' else past)
        update=calc(f,zero if cut=='cut' and c==0 else past,local,lim)
        z=add('select',first,local,update)
        add('write',c,z)
        sums.append(z)
    n=16*lim if f=='plus' else lim
    out=tab(diff(*sums,n),np.arange(2*n+1)>n)
    if labels is not None:out=tab(out,labels)
    return Program(dict(initial=[0,0,0],nodes=nodes,out=out))

def values(xs,progs):
    data=np.zeros((len(xs),16,4),int)
    lengths=np.array(list(map(len,xs)))
    assert lengths.min()>=1 and lengths.max()<=16
    for r,x in enumerate(xs):data[r,:len(x)]=x
    mask=np.arange(16)[None,:]<lengths[:,None]
    cache={}
    def reduce(m,f,s,ix):
        key=m,f,s,ix
        if key not in cache:
            a=op(m,data[:,:,ix[0]],data[:,:,ix[1]])
            if s:a=a*a
            if f=='plus':z=a.sum(1)
            elif f=='min':z=np.where(mask,a,256).min(1)
            elif f=='max':z=a.max(1)
            else:raise ValueError(f)
            cache[key]=z
        return cache[key]
    ab=np.array([(reduce(m,f,s,u),reduce(m,f,s,v)) for m,f,s,u,v in progs])
    a,b=ab.transpose(1,0,2)
    return (a>b).astype(int),abs(a-b)/(a+b+1)

class Bank:
    def __init__(self,xs,ps):
        self.x=xs
        self.ps=ps
        self.s,self.mag=values(xs,ps)
        self.static=np.column_stack([abs(self.s.mean(1)-.5),self.mag.mean(1),self.mag.std(1)])
    def data(self,ids,y):
        h=fit(self.s,ids,y)
        pred=use(self.s,h)
        err=pred[:,ids]!=y
        e=err.mean(1)
        z=self.mag[:,ids]
        stats=np.column_stack([1-e,e==0,e**2,1/(1+err.sum(1)),(z*err).mean(1),
                    (z*err).max(1),z.mean(1),self.static,h[:,0]!=h[:,1],abs(np.mean(y)-.5)*np.ones(len(h))])
        return stats,pred,h

def offers(rng,n,lo,hi):
    return [rng.integers(8,size=(int(rng.integers(lo,hi+1)),4)) for _ in range(n)]
