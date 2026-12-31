"""Lower a learned sparse polynomial and intervene on its joint predicates."""
import numpy as np
from bookflow.compile import Emitter
from .pool import artifact,inputs,aggregate
from .compile import BITS,emit
from .port import columns
from .records import require

I,J=np.triu_indices(60,1)


def quantize(reset,bias,weights,coeff,indices,edit='intact'):
    values=np.r_[bias,weights,coeff[indices]]
    require(np.isfinite(values).all(),'finite score')
    scale=min(1024.,3900/max(float(abs(values).sum()),1.))
    vals=np.rint(values*scale).astype(int).tolist()
    pairs=[[int(I[i]),int(J[i]),v] for i,v in zip(indices,vals[61:])]
    return [5,[int(reset),vals[0],vals[1:61],pairs,edit]],scale


def build(spec):
    if not spec[0]:
        return emit(spec)
    reset,b,w,pairs,edit=spec[1]
    require(spec[0]==5 and reset in (0,1) and edit in ['intact','cut','sham'],'edit')
    require(len(w)==60 and len(pairs)<=24 and all(0<=i<j<60 for i,j,_ in pairs)
            and len(set((i,j) for i,j,_ in pairs))==len(pairs),'terms')
    values=[b,*w]+[u for i,j,u in pairs]
    require(all(type(u) is int for u in values) and sum(map(abs,values))<=4000,'score')
    c=Emitter()
    current,end=inputs(c)
    prev=[c.latch(end,t) for t in current]
    one,zero=c.literal(1),c.literal(0)
    def sign(i):
        return c.gather((current+prev)[i//10],BITS[i%10])
    # Accumulate signed effects. All reachable total scores fit the last gather.
    offset=sum(map(abs,values))
    total=c.literal(offset+b-sum(w))
    for bank,chunk in ((current,w[:30]),(prev,w[30:])):
        total=c.add(total,aggregate(c,bank,[2*v for v in chunk]))
    for i,j,v in pairs:
        left,right=sign(i),sign(j)
        eq=c.eq(right,left) if edit=='sham' else c.eq(left,right)
        term=c.choose(eq,c.literal(v),c.literal(-v))
        total=c.add(total,c.node('affine',term,int(edit!='cut'),0))
    out=c.gather(total,[int(t>=offset) for t in range(2*offset+1)])
    if reset:
        valid=c.latch(end,one)
        out=c.choose(c.eq(valid,one),out,zero)
    return artifact(c,out,spec)


def logit(spec,x):
    a=columns(x)*2-1
    if not spec[0]:
        return a[:,spec[1][0]].reshape(len(x),-1)
    reset,b,w,pairs,edit=spec[1]
    p=a@w+b
    if edit!='cut':
        for i,j,v in pairs:
            p+=v*a[:,i]*a[:,j]
    p=p.reshape(len(x),-1)
    if reset:
        p[:,0]=-4000
    return p
