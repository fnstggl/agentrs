"""Lower induced laws to D01. No table indexed by the output target."""
import numpy as np
from .graph import Program
from .junction_episode import inputs,emit as partial

Q=1000

def emit(model,plan,laws,G,cut=False):
    mode,t=plan
    if mode=='bare':
        return partial(model,plan,laws,G)
    x=inputs(model,G,mode)
    nodes=[['input'],['constant',0]]
    def node(*v):
        nodes.append(list(v))
        return len(nodes)-1
    def expr(e,a,b):
        if e=='a':return a
        if e=='b':return b
        i,u=expr(e[1],a,b)
        if e[0]=='inv':
            if u.min()<=0 or u.max()>=16384:raise OverflowError()
            tab=np.r_[0,np.rint(Q*Q/np.arange(1,int(u.max())+1)).astype(int)]
            return node('gather',i,tab.tolist()),tab[u]
        if e[0]!='+':raise ValueError('unsupported law')
        j,v=expr(e[2],a,b)
        return node('combine',i,j),u+v
    def build(tree):
        if isinstance(tree,int):
            vals=np.rint(Q*x[:,tree]).astype(int)
            return node('gather',0,vals.tolist()),vals
        op,l,r=tree
        return expr(laws[op],build(l),build(r))
    try:
        root,_=build(t)
        out=node('affine',root,10**7//Q,0)
        if sum(1+(len(v[2]) if v[0]=='gather' else 0) for v in nodes)>65536:
            raise OverflowError()
    except OverflowError:
        # Score partial exports but refuse edge credit.
        return partial(model,plan,laws,G)[0],False
    edge=False
    if nodes[root][0]=='combine':
        for arg in [1,2]:
            if isinstance(t[arg],int) and t[arg]<x.shape[1]-2:
                edge=True
                if cut:nodes[root][arg]=1
                break
    return Program(dict(initial=[],nodes=nodes,out=out)).dump(),edge
