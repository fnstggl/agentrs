"""Single-preset instrument. Only integer orders enter and noisy sums leave."""
import numpy as np
from .records import require
from .port import OPEN


def open_meters(history,step,count):
    rng=np.random.default_rng([804261,history,step])
    route=rng.random((count,5)).argsort(axis=1)
    speed=rng.integers(1,4,(count,5))
    cycle=rng.random((count,5)).argsort(axis=1)
    tap=np.zeros_like(cycle)
    g=np.arange(count)[:,None]
    tap[g,cycle]=np.roll(cycle,1,axis=1)
    lag=rng.integers(2,size=(count,1)).astype(bool)
    a=rng.uniform(.85,1.15,(count,1,1))*(1-2*rng.integers(2,size=(count,1,1)))
    b=rng.uniform(-2,2,(count,1,1))
    cursor=0

    def buy(x):
        nonlocal cursor
        require(cursor in (0,4) and x.shape==(count,4,6) and x.dtype.kind=='i'
                and x.min()>=0 and x.max()<=1023,'practice request')
        if not cursor:
            require((x[:,:2]==np.array(OPEN)).all(),'opening')
        z=np.zeros_like(x)
        for i in range(4):
            u=v=np.zeros_like(tap)
            for j in range(6):
                c=x[:,i,j,None]
                h=np.where(lag,(u+v[g,tap]+1)//2,u)
                drive=(c>>(5+route))&1
                v,u=u,((4-speed)*h+8*speed*drive+2)//4
                z[:,i,j]=(u*((c>>np.arange(5))&1)).sum(1)
        cursor+=4
        return a*z+b+rng.normal(0,.8,x.shape)
    return buy
