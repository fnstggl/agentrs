"""Order-independent sufficient statistics and per-fragment incremental errors."""
from functools import lru_cache
import ctypes as C
import numpy as np
from .records import CACHE,require
from .edits import flags,target,parents,count,signals,bank,descriptors
from .port import check

PTR=np.ctypeslib.ndpointer(dtype=np.uint64,flags=('C_CONTIGUOUS','ALIGNED'))


@lru_cache(1)
def native():
    f=C.CDLL(str(CACHE/'loss.so')).marking_loss
    f.argtypes=[C.c_int]*3+[PTR]*3+[np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')]
    f.restype=C.c_int
    return f


def pad(v):
    if v.shape[-1]%8:
        v=np.pad(v,[(0,0)]*(v.ndim-1)+[(0,8-v.shape[-1]%8)])
    return np.ascontiguousarray(v,dtype=np.uint8).view(np.uint64)


def update(n,old,site,inputs,terms,y):
    last,buf=old
    out=np.zeros(12168,np.int32) if last==0 else np.frombuffer(buf,np.uint8).astype(np.int32)
    require(inputs.shape==(4,len(y)) and terms.shape==(12168,len(y)) and len(y)==(n+7)//8
            and len(out)==12168 and native()(n,last,site,inputs,terms,y,out)==0,'packed grade')
    return out


def incremental(x,y,state):
    check(x,y)
    k=state.get('n',0)
    v=flags(x[k:])
    z=np.packbits(np.asarray(y[k:])^y[0][0],axis=1,bitorder='little')[:,0]
    if k:
        v=np.concatenate((np.frombuffer(state['v'],np.uint8).reshape(12,k),v),axis=1)
        z=np.concatenate((np.frombuffer(state['z'],np.uint8),z))
    state.update(n=len(x),v=v.tobytes(),z=z.tobytes())
    current=count(v^z)
    flag=int(current.argmin())
    if not current[flag]:
        return v,z,flag,np.empty((0,2),dtype=np.int64),np.array([]),None,None
    if 'rows' in state:
        old=np.frombuffer(state['rows'],np.int32).reshape(-1,2)
        g,a,b,p=signals(v[:,k:],old)
        rows=old[((z[k:]&~(g&p))==0).all(1)].astype(np.int64)
        g,a,b,p=signals(v,rows)
        loss=count((g&p)^z)
    else:
        rows,loss=parents(v,z)
    state['rows']=rows.astype(np.int32).tobytes()
    return v,z,flag,rows,loss,descriptors(v,z,rows),bank(v,True)
