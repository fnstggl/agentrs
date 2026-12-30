"""Anonymous cross-station evidence, learned from paid leave-one-out interventions."""
import numpy as np
from .bench import MASK,FEED,condition
from .graph import check


def features(tapes):
    # Input rows are (station, stock, success) only. -1 means padding.
    station,mask,y=np.moveaxis(np.asarray(tapes),-1,0)
    observed=station[:,:,None]==np.arange(5)
    missing=1-((mask[:,:,None]>>np.arange(8))&1)
    tests=observed.sum(1)
    wins=(observed*y[:,:,None]).sum(1)
    def count(v):
        return (observed.transpose(0,2,1)*v[:,None,:])@missing
    excluded=count(y)
    failures=count(1-y)
    unique=count((1-y)*(missing.sum(2)==1))
    viable=(excluded==0).astype(float)
    local=np.stack([tests[:,:,None]+viable*0,wins[:,:,None]+viable*0,excluded,
                   failures,unique,viable,failures*viable,
                   failures/np.maximum(1,(tests-wins)[:,:,None])],axis=-1)
    peer=(local.sum(1,keepdims=True)-local)/4
    return np.concatenate((local,peer),axis=3).astype(float)


def transform(z,peer=True):
    x=z.reshape(-1,16).copy()
    if not peer:
        x[:,8:]=0
    # Identical fixed feature map at all training budgets.
    rng=np.random.default_rng(77631)
    return np.tanh(x@rng.normal(size=(16,128))*.28+rng.normal(size=(1,128)))


def score_slots(data,weights,peer=True):
    flip=data[0][1][0]
    tape=[[i,m,y[0]^flip] for (i,m,r),y in data[8:]]
    z=features([tape or [[-1,0,0]]])
    return (transform(z,peer)@weights).reshape(5,8)


def choose(data,slots,joint=True,reverse=False):
    keep,mass,p,_=condition(data,joint)
    if keep:
        return [*map(int,FEED),0]
    value=slots@((MASK[None,:]>>np.arange(8)[:,None])&1)
    choices=[]
    for mode,c in np.argwhere(mass>0):
        allowed=p[mode,c]>0
        v=np.where(allowed,value,-np.inf)
        ids=(len(MASK)-1-v[:,::-1].argmax(1)) if reverse else v.argmax(1)
        program=[*MASK[ids].tolist(),int(mode)]
        choices.append((float(v.max(1).sum()),program))
    check(len(choices)>0)
    if reverse:
        choices.reverse()
    return max(choices,key=lambda a:a[0])[1]
