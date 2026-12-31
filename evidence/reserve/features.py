"""Permutation-equivariant summaries of paid words through the indicated prefix."""
import numpy as np
from .port import history
from .records import require


def counts(x,y,size):
    # One batch dimension. Caller supplies only the already observed prefix.
    x,y = (np.asarray(a,np.int32) for a in (x,y))
    batches,n,k = x.shape
    require(k==14 and y.shape==x.shape and 2<=n<=32,'shape')
    require(x.min()>=0 and x.max()<=size and y.min()>=0 and y.max()<=1,'vocabulary')
    z = y^y[:,0,0,None,None]
    require((z[x==0]==0).all(),'idle')
    active = np.eye(size+1,dtype=np.int32)[x]*z[...,None]
    past = active.cumsum(2,dtype=np.int32)-active
    prev = np.take_along_axis(past,x[...,None],axis=3)[...,0]
    admitted = past.sum(-1)
    group = ((prev>0)*2+z)*5 + np.minimum(admitted//2,4)
    ir,it,ip = np.nonzero(x)
    singles = np.zeros((batches,size,20),np.float32)
    np.add.at(singles,(ir,x[ir,it,ip]-1,group[ir,it,ip]),1)
    pair = np.zeros((batches,size,size,40),np.float32)
    ir,it,ip,role = np.nonzero(past)
    indices = ir,it,ip
    j = x[indices]
    ok = (j>0)&(j!=role)
    bucket = group[indices]+20*(past[ir,it,ip,role]>1)
    np.add.at(pair,(ir[ok],j[ok]-1,role[ok]-1,bucket[ok]),1)
    pair = np.log1p(pair)+np.log1p(pair.transpose(0,2,1,3))
    marginal = np.log1p(singles)
    return np.concatenate([pair,marginal[:,None]+marginal[:,:,None]],axis=-1)


def query(x,y):
    history(x,y,len(x))
    return counts([x],[y],24)[0]


def lesson(data):
    x,y = [np.asarray(a,np.int32) for a in zip(*data)]
    features = counts(x[:,:16],y[:,:16],14)
    tests = x[:,16:,[0,2]]-1
    refuse = 1-(y[:,16:,3]^y[:,0,0,None])
    require((tests>=0).all() and (tests<14).all() and (tests[:,:,0]!=tests[:,:,1]).all(),'tests')
    return (features,tests.astype(np.int64),refuse.astype(np.float32))
