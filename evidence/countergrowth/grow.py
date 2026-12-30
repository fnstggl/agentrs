"""Construct an expression DAG from anonymous channels. No evaluator imports."""
from itertools import combinations
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import pdist
from lab.graph import Program

def fusion(x):
    # At most 16 fields. A group is an induced fragment, not a raw ID.
    tree=linkage(pdist(x.T),method='average')
    key=cut_tree(tree,n_clusters=4).ravel()
    return [tuple(np.where(key==k)[0].tolist()) for k in range(4)]

def language(x):
    g=fusion(x)
    parts=[(i,) for i in range(len(g))]
    for i,j in combinations(range(len(g)),2):
        parts.extend((i,j,k) for k in range(6))
        parts.append((j,i,1))
    out=[((0,),(1,))]   # incumbent uses raw channels, handled separately
    for p,q in combinations(parts,2):
        if set(p[:2]).isdisjoint(q[:2]):
            out.append((p,q))
    return g,out

def operands(x,g,expr):
    t=[(4*x[:,c].sum(1)+len(c)//2)//len(c) for c in g]
    vals={}
    def f(p):
        if p not in vals:
            a=t[p[0]]
            if len(p)==1:v=a
            else:
                b=t[p[1]]
                k=p[2]
                if k==0:v=(a+b+1)//2
                if k==1:v=(a-b+121)//2
                if k==2:v=abs(a-b)
                if k==3:v=np.maximum(a,b)
                if k==4:v=np.minimum(a,b)
                if k==5:v=(a*b+60)//120
            vals[p]=v
        return vals[p]
    return np.array([(4*x[:,0],4*x[:,1])]+[(f(p),f(q)) for p,q in expr[1:]])

def compile_dag(g,expr,index,labels=None,mode='live'):
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    token=add('input')
    zero=add('constant',0)
    cells=[]
    for j in range(16):
        v=add('gather',token,[t%31 if t//31==j else 0 for t in range(496)])
        cells.append(add('combine',add('read',j),v))
        add('write',j,cells[-1])
    def sub(a,b):return add('combine',a,add('affine',b,-1,120))
    def tab(a,fn,end=240):return add('gather',a,[int(fn(i)) for i in range(end+1)])
    def group(i):
        c=g[i]
        s=cells[c[0]]
        for j in c[1:]:s=add('combine',s,cells[j])
        return tab(s,lambda u:(4*u+len(c)//2)//len(c),30*len(c))
    def part(p):
        a=group(p[0])
        if len(p)==1:return a
        b=group(p[1])
        k=p[2]
        if k==0:return tab(add('combine',a,b),lambda u:(u+1)//2)
        if k==1:return tab(sub(a,b),lambda u:(u+1)//2)
        if k==2:return tab(sub(a,b),lambda u:abs(u-120))
        if k in (3,4):
            cond=add('compare',tab(sub(a,b),lambda u:u>120),zero)
            return add('select',cond,*((b,a) if k==3 else (a,b)))
        return tab(add('combine',add('affine',a,121,0),b),
                   lambda u:((u//121)*(u%121)+60)//120,14640)
    if index==0:a,b=[add('affine',v,4,0) for v in cells[:2]]
    else:a,b=map(part,expr[index])
    # Identical computation and charge. Only the selected input edge changes.
    spare=add('combine',a if mode=='sham' else b,zero)
    out=tab(sub(a,zero if mode=='cut' else b),lambda u:u>120)
    if labels is not None:out=add('gather',out,list(map(int,labels)))
    return Program(dict(initial=[0]*16,nodes=nodes,out=out))

def fit(slots,ids,y):
    z=slots[:,ids]
    return np.stack([((z==j)@(2*y.astype(int)-1)>0) for j in [0,1]],1).astype(int)

def use(slots,h):
    return np.take_along_axis(h,slots,axis=1)

class Bank:
    def __init__(self,x):
        assert x.shape==(72,16)
        self.x=x
        self.g,self.expr=language(x)
        a,b=operands(x,self.g,self.expr).transpose(1,0,2)
        self.raw=a-b
        self.s=(self.raw>0).astype(int)
        self.mag=abs(self.raw)/120
        self.depth=np.array([int(len(p)>1)+int(len(q)>1) for p,q in self.expr])
        self.static=np.stack([self.depth,self.mag.mean(1),self.mag.std(1),
                            abs(self.s.mean(1)-.5),np.arange(len(a))==0],1)
        self.d=np.sqrt(((x[:,None,:].astype(float)-x[None,:,:])**2).mean(2))/30
    def data(self,ids,y):
        h=fit(self.s,ids,y)
        pred=use(self.s,h)
        err=(pred[:,ids]!=y)
        margin=self.mag[:,ids]
        wrong=(err*margin)
        features=np.column_stack([self.static,err.sum(1),err.mean(1),
            margin.mean(1),wrong.mean(1),wrong.max(1),np.mean(err&(margin>.12),1),
            np.mean((~err)&(margin>.12),1),abs(self.s[:,ids].mean(1)-.5),
            (h[:,0]!=h[:,1]),np.full(len(h),len(ids)/32)])
        # Paid prequential mistakes, before fitting that response.
        history=self.s[:,ids]
        step=(2*y-1)[None,:]
        acc=np.stack([np.cumsum((history==j)*step,axis=1) for j in (0,1)],1)
        pre=np.take_along_axis(acc,history[:,None,:],axis=1)[:,0]-step
        surprise=((pre>0)!=y)
        features=np.column_stack([features,surprise.mean(1),
                    (surprise*margin).mean(1),(surprise*(abs(pre)>=2)).mean(1)])
        return features,pred,h
    def plan(self,ids,y,critic):
        f,p,h=self.data(ids,y)
        value=critic.predict(f)
        # One vote per partition, including complementary encodings.
        rank=np.argsort(-value,kind='stable')
        seen=set()
        keep=[]
        for k in rank:
            key=(self.s[k]^self.s[k,0]).tobytes()
            if key in seen:continue
            seen.add(key)
            keep.append(k)
            if len(keep)==20:break
        ix=np.array(keep)
        pred=p[ix]
        confidence=.5+.49*np.minimum(1,self.mag[ix]*9)
        pos=.5+(2*pred-1)*(confidence-.5)
        w=np.exp(35*(value[ix]-value[ix[0]]))
        w/=w.sum()
        prob=w@pos
        rival=pred!=pred[0]
        options=np.setdiff1d(np.arange(len(self.x)),ids)
        # Forecast each possible purchase and pick a revised hypothesis
        # under that reply. All legal labels remain unobserved here.
        moves=[]
        loc=[]
        for likelihood in (1-pos,pos):
            score=value[ix,None]+np.log(likelihood)/35
            best=np.argmax(score,axis=0)
            loc.append(ix[best])
            moves.extend([rival[best].mean(1),score.max(0)-score[0],
                          value[ix[0]]-value[ix[best]],rival.mean(0)])
        near=self.d[:,ids]
        simple=np.column_stack([near.min(1),near.mean(1),self.d.mean(1),
                       self.d.std(1),self.x.std(1)/30,np.full(72,len(ids)/32)])
        full=np.column_stack([simple,prob*(1-prob),w@rival,self.mag[ix[0]],
                     np.full(72,value[ix[0]]),*moves])
        return int(ix[0]),h,(options,simple,full,prob,np.array(loc),ix,value)
