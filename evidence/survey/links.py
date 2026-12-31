"""Conditional motion equations. Each compatible component is free up to one orientation."""
import numpy as np
from .records import require
from .port import model

ROW,COL=np.divmod(np.arange(576),24)
DY=np.array([0,1,0,-1,0])
DX=np.array([1,0,-1,0,0])
R=np.abs(ROW[:,None]-ROW)
C=np.abs(COL[:,None]-COL)
DIST=(np.minimum(R,24-R)**2+np.minimum(C,24-C)**2).astype(np.int32)


def sites(x):
    x=np.asarray(x,dtype=np.int32)
    r,c=np.divmod(x[:,0],24)
    rows=(r[:,None]+DY[x[:,1:]].cumsum(1))%24
    cols=(c[:,None]+DX[x[:,1:]].cumsum(1))%24
    return np.column_stack((x[:,0],rows*24+cols)).astype(np.int32)


def pairs(x,kind):
    pos=sites(x)
    if kind=='lag':
        ref=pos[:,np.maximum(0,np.arange(pos.shape[1]-1)-1)]
    elif kind=='run':
        moves=np.asarray(x)[:,1:]
        change=np.column_stack((np.ones(len(pos),bool),moves[:,1:]!=moves[:,:-1]))
        ref=np.take_along_axis(pos,np.maximum.accumulate(change*np.arange(moves.shape[1]),1),1)
    elif kind=='edge':
        ref=pos[:,:-1]
    else:
        require(kind=='start','unknown reference')
        ref=np.broadcast_to(pos[:,:1],pos[:,1:].shape)
    return pos[:,1:],ref


def simple(x,y):
    x=np.asarray(x)
    target=np.abs(y)
    if np.all(target==1):
        return model('flat')
    for k in range(4):
        if np.array_equal(target,1+(x[:,1:]==k)):
            return model('key',direction=k)
    return None


def join(a,b,d):
    # Traverse each comparison graph, assigning +1 to its first vertex.
    neighbors={}
    for i,j,v in zip(a.ravel().tolist(),b.ravel().tolist(),(3-2*d).ravel().tolist()):
        neighbors.setdefault(i,[]).append((j,v))
        neighbors.setdefault(j,[]).append((i,v))
    val=[0]*576
    tag=[-1]*576
    sizes=[]
    for i in sorted(neighbors):
        if val[i]:
            continue
        queue=[i]
        val[i]=1
        for u in queue:
            tag[u]=len(sizes)
            for v,s in neighbors[u]:
                expect=val[u]*s
                if not val[v]:
                    val[v]=expect
                    queue.append(v)
                elif val[v]!=expect:
                    return None
        sizes.append(len(queue))
    return dict(label=np.array(val,np.int8),comp=np.array(tag,np.int32),sizes=sizes)


def infer(x,y):
    d=np.abs(y)
    out={}
    for k in ('lag','run'):
        state=join(*pairs(x,k),d)
        if state is not None:
            out[k]=state
    return out


def forecast(spec,x):
    law=spec['kind']
    if law=='flat':
        return np.ones((len(x),len(x[0])-1),np.int8)
    if law=='key':
        return 1+(np.asarray(x)[:,1:]==spec['direction'])
    v=np.asarray(spec['field'])
    a,b=pairs(x,law)
    return 1+(v[a]!=v[b])


def summary(states):
    return {k:dict(sizes=z['sizes'],visits=sum(z['sizes']),
            free=576-sum(z['sizes'])+len(z['sizes'])-1) for k,z in states.items()}
