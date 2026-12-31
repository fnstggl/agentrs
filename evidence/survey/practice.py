"""Batched paid Edge orders. The training side sees only submitted orders and replies."""
import numpy as np
from .records import digest,require
from .port import OPEN,prices

BATCH=100


def schedule(group,block):
    # Public schedule independent of the instrument.
    rng=np.random.default_rng([912031,group,block])
    start=rng.integers(576,size=BATCH)
    spin=rng.integers(4,size=BATCH)
    halves=rng.random((BATCH,48)).argsort(1)[:,:28]
    r,c=np.divmod(start,24)
    directions=np.concatenate([np.zeros((BATCH,2),int),1+2*(halves//24)],axis=1)
    along=np.column_stack([np.zeros(BATCH,int),np.full(BATCH,12),halves%24])
    dr=np.array([0,1,0,-1])[spin,None]
    dc=np.array([1,0,-1,0])[spin,None]
    origins=(r[:,None]+dr*along)%24*24+(c[:,None]+dc*along)%24
    commands=np.broadcast_to(((directions+spin[:,None])%4)[:,:,None],(BATCH,30,12))
    orders=np.concatenate([origins[:,:,None],commands],axis=2)
    x=np.concatenate([np.broadcast_to(OPEN,(BATCH,2,13)),orders],axis=1)
    return x.astype(np.int16)


def instrument_fixture(group,block):
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng([118510,group,block])
    scale=rng.choice([.9,1.2,1.8,2.1],BATCH)
    raw=rng.standard_normal((BATCH,24,24))
    display=1-2*rng.integers(2,size=BATCH)
    for w in np.unique(scale):
        mask=scale==w
        raw[mask]=gaussian_filter(raw[mask],(0.,w,w),mode='wrap',truncate=4.)
    return (raw>=0).astype(np.int8),display


def purchase(group,block):
    x=schedule(group,block)
    surface,display=instrument_fixture(group,block)
    # Each order is straight. Include the launch as comparison site zero.
    delta=np.arange(13)
    direction=x[:,:,1]
    start=x[:,:,0,None]
    rows=(start//24+np.array([0,1,0,-1,0])[direction,None]*delta)%24
    cols=(start%24+np.array([1,0,-1,0,0])[direction,None]*delta)%24
    v=surface[np.arange(BATCH)[:,None,None],rows,cols]
    y=(display[:,None,None]*(1+(v[:,:,1:]!=v[:,:,:-1]))).astype(np.int8)
    return x,y


def targets(x,y,group,block):
    from .links import sites
    require(x.shape==(BATCH,32,13) and y.shape==(BATCH,32,12),'batch')
    pos=sites(x[:,2:].reshape(-1,13)).reshape(BATCH,30,13)
    rel=np.cumprod(3-2*np.abs(y[:,2:]),axis=2,dtype=np.int8)
    # Every order begins at a known site. Recover relative signs from Edge replies.
    rng=np.random.default_rng([51351,group,block])
    phase=1-2*rng.integers(2,size=BATCH)
    n=rng.integers(6,27,size=BATCH)
    grid=np.zeros((BATCH,576),np.int8)
    inp=grid.copy()
    ix=np.arange(BATCH)
    grid[ix,pos[:,0,0]]=phase
    for j in range(30):
        a=grid[ix,pos[:,j,0]]
        require(np.all(a!=0),'unseen launch')
        b=a[:,None]*rel[:,j]
        old=grid[ix[:,None],pos[:,j,1:]]
        require(np.all((old==0)|(old==b)),'inconsistent signs')
        grid[ix[:,None],pos[:,j,1:]]=b
        inp[n==j+1]=grid[n==j+1]
    future=np.where(inp==0,grid,0).astype(np.int8)
    require((np.count_nonzero(future,axis=1)>0).all(),'future')
    return inp.reshape(-1,24,24),future.reshape(-1,24,24),n


def batch(group,block):
    x,y=purchase(group,block)
    inp,future,n=targets(x,y,group,block)
    h=lambda a:digest(a.tobytes())
    return inp,future,dict(orders=h(x),replies=h(y),inputs=h(inp),future=h(future),
             caps=n.tolist(),count=BATCH,price=prices(32*BATCH),supervised=int(np.count_nonzero(future)))
