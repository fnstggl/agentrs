"""Given public outcomes, each routing choice gives a linear model for the gains."""
import numpy as np
from .port import history

ACCEPT=[1,2,3]
DENY=([2,3,4],[3,4,0])
READ=[2,1,1]
LOG=np.log((10+np.arange(-8,9))/20.)


def matrix(x,y,writes,read):
    # Each register points to a signed one-hot address or zero. Keep
    # immediate predictions distinct from subsequent response updates.
    a,b=np.asarray(x,dtype=int),np.asarray(y,dtype=int)
    n,t=a.shape
    keys=a//2
    directions=(a%2)*2-1
    rows=np.zeros((t,n,14),np.int8)
    cells=np.zeros((n,3),np.int16)
    ids=np.arange(n)
    write=np.asarray(writes)
    for j in range(t):
        d=directions[:,j]
        for i,u in enumerate(read):
            if u:
                v=cells[:,i]
                rows[j,ids,np.maximum(0,np.abs(v)-1)]+=u*np.sign(v)*d
        choice=np.column_stack((np.zeros(n,int),d*(keys[:,j]+1),cells))
        cells=np.take_along_axis(choice,write[(b[:,j]>0).astype(int)],axis=1)
    return rows.transpose(1,0,2).reshape(-1,14)


def ll(f,y):
    v=f*y
    return np.maximum(LOG[8+v].sum(axis=-1),LOG[8-v].sum(axis=-1))


def dots(x,y):
    q=(x%2*2-1)*y
    raw=q.sum()
    return np.array([abs(raw)]+[abs(raw-2*q[x//2==j].sum()) for j in range(1,14)])


def control(x,y):
    u=dots(x,y)
    a=x.ravel()
    j=int(u.argmax())
    f=np.where((j!=0)&(a//2==j),-5,5)*(2*(a%2)-1)
    return [j,[],[],[]],float(ll(f,y.ravel()))


def ridge(m,y):
    x=m.astype(float)
    # Prior variance 2.5 on the latent gains, response level 5*y.
    prior=10*np.eye(x.shape[1])
    prior[1,1]=6.25
    v=np.linalg.solve(x.T@x+prior,5*(x.T@y))
    v[0]=0
    return v


def refine(m,y,start):
    grid=np.array([-2,-1,1,2],np.int32)
    p=grid[np.abs(start[:,None]-grid).argmin(1)]
    p[0]=0
    p[1]=2 if start[1]>=0 else -2
    fees=0
    for j in range(10):
        old=p.copy()
        for k in range(1,14):
            candidates=grid[[0,-1]] if k==1 else grid
            z=m@p
            f=z[None,:]+(candidates-p[k])[:,None]*m[None,:,k]
            vals=LOG[8+f*y].sum(1)
            p[k]=candidates[vals.argmax()]
            fees+=len(vals)
        if np.array_equal(old,p):
            break
    return p,fees


def fit(x,y,name):
    history(x,y)
    if name=='old':
        return [0,[],[],[]],{}
    if name=='zero':
        return [-1,[0]*14,[[0]*3]*2,[0]*3],{}
    a=np.asarray(x,dtype=int)
    b=np.asarray(y,dtype=int)
    incumbent,val=control(a,b)
    if name=='keys':
        return incumbent,dict(ll=val)
    best=incumbent
    detail=dict(control=incumbent[0],start=val,trials=0,entries=[])
    for denial in DENY:
        w=[denial,ACCEPT]
        m=matrix(a,b,w,READ)
        if name in ('library','random'):
            rng=np.random.default_rng(425951 if name=='library' else 980992+len(x))
            v=rng.choice(np.array([-2,-1,1,2],dtype=np.int16),(2048,14))
            v[:,0]=0
            v[:,1]=2
            values=ll(v@m.T,b.ravel())
            p=v[values.argmax()]
            detail['trials']+=len(v)
        else:
            r=ridge(m,b.ravel())
            if name=='ridge':
                p=np.clip(np.rint(r),-2,2).astype(int)
                detail['trials']+=1
            elif name=='climb':
                p,cost=refine(m,b.ravel(),r)
                detail['trials']+=cost
            else:
                raise ValueError('solver')
        loss=float(ll(m@p,b.ravel()))
        s=[-1,p.tolist(),w,READ]
        detail['entries'].append([s,loss])
        if loss>val:
            best,val=s,loss
    return best,detail
