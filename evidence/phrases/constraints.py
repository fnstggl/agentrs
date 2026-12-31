"""Local consequences of paid costs. No host, generator or evaluation access."""
import numpy as np
from .records import require

LAWS = ('optimal','suffix')
BITS = ((np.arange(8)[:,None]>>np.arange(3))&1).astype(np.int8)


def aligned(x,y):
    a,b = np.asarray(x,dtype=np.int32),np.asarray(y,dtype=np.int32)
    require(a.shape==b.shape==(len(x),28) and len(x)>=2 and abs(b[0,0])==4,'prefix')
    return a,b if b[0,0]==4 else -b


def address(i,j):
    return np.where((i>0)&(j>0),(i-1)*24+j-1,576)


def clauses(a,d,kind):
    # Use the last two observed deltas to test a proposed update at this location.
    require(kind in LAWS,'mode')
    prior = np.pad(a,((0,0),(2,0)))
    p,q,z = (v.ravel() for v in (prior[:,:-2],prior[:,1:-1],prior[:,2:]))
    table = np.stack((address(q,z),address(p,q),address(z,q)),1)
    paid = np.pad(d,((0,0),(2,0)))
    b,c = (v.reshape(-1,1) for v in (paid[:,1:-1],paid[:,:-2]))
    loss = np.where(BITS[:,0],5-b,4)
    op = 8-b-c
    if kind=='optimal':
        loss = np.minimum(loss,4)
        op = np.minimum(loss,op)
    possible = np.where(BITS[:,1]&BITS[:,2],op,loss)==d.reshape(-1,1)
    for i,j in ((0,1),(0,2),(1,2)):
        possible &= (table[:,i:i+1]!=table[:,j:j+1])|(BITS[:,i]==BITS[:,j])
    return table,possible


def closure(table,possible):
    # -1 means unresolved, 0 forbidden, 1 allowed. Address 576 is padding.
    fixed = np.full(577,-1,np.int8)
    fixed[-1]=0
    permitted = possible.copy()
    iterations = 0
    while True:
        iterations += 1
        known = fixed[table]
        for k in range(3):
            allowed = known[:,k:k+1]
            permitted &= (allowed<0)|(allowed==BITS[:,k])
        if not permitted.any(1).all():
            return None
        trial = fixed.copy()
        for j in range(3):
            for v in (0,1):
                idx = table[~permitted[:,BITS[:,j]!=v].any(1),j]
                if np.any(trial[idx]==1-v):
                    return None
                trial[idx] = v
        grid = trial[:-1].reshape(24,24)
        for v in (0,1):
            count = (grid==v).sum(1)
            if np.any(count>12):
                return None
            grid[(grid==-1)&(count==12)[:,None]]=1-v
        if np.array_equal(fixed,trial):
            break
        fixed = trial
    # A permitted index uses exactly the three current relation bits.
    keep = (fixed[table]<0).any(1)
    masks = (permitted[keep]@(1<<np.arange(8))).astype(np.int32)
    return dict(fixed=fixed[:-1].reshape(24,24),index=table[keep],masks=masks,
                passes=iterations,seen=int(np.count_nonzero(fixed[:-1]>=0)))


def infer(a,d):
    return {k:state for k in LAWS if (state:=closure(*clauses(a,d,k))) is not None}


def verify(a,b,kind,mat):
    link = np.zeros((25,25),np.int32)
    link[1:,1:] = mat
    prev = np.zeros(len(a),np.int32)
    both = np.zeros(len(a),bool)
    one = two = np.zeros(len(a),np.int32)
    output = []
    for curr in a.T:
        allowed = link[prev,curr]
        result = np.where(allowed,5-one,4)
        triple = 8-one-two
        if kind=='optimal':
            result = np.minimum(result,4)
            triple = np.minimum(triple,result)
        result = np.where(both&link[curr,prev],triple,result)
        output.append(result)
        both,prev,two,one = allowed,curr,one,result
    z = np.stack(output,1)
    return int(np.count_nonzero(z!=b)),z


def compact(a,d):
    if np.all(d==4):
        return dict(kind='line')
    where = a[d!=4]
    if where.size and where[0]!=0 and np.array_equal(4-(a==where[0]),d):
        return dict(kind='key',glyph=int(where[0]))
    return None
