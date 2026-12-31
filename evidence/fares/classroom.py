"""Draw resettable teaching meters. Expose only actions and noisy purchases."""
import numpy as np
from .practice import orders,respond
from .records import require


def setup(h,t,b):
    r=np.random.default_rng([81521,h,t])
    width=int(r.integers(3,6))
    size=4*width
    donor=r.random((b,size)).argsort(1)//width
    priority=r.random((b,size))
    shared=r.random((b,1))<.5
    priority-=shared&(donor==donor[:,:1])
    receiver=priority.argsort(1).argsort(1)//width
    life=r.integers(2,4,(b,1))
    law=r.integers(2,size=(b,1)).astype(bool)
    sign=1-2*r.integers(2,size=(b,1))
    def price(groups,x,orientation):
        c=respond(groups,life,law,x)
        noise=(r.random(c.shape)<.1)*r.integers(1,9,c.shape)
        return orientation*((c+noise)%9)
    first=orders(r,b,size)
    y0=price(donor,first,sign)
    subset=1+r.random((b,size-1)).argsort(1)[:,:8]
    second=orders(r,b,size)[:,:15].copy()
    second[:,3:11,0::2]=3
    second[:,3:11,1::2]=4*subset[:,:,None]
    y=price(receiver,second,-sign)
    test=1+r.random((b,size-1)).argsort(1)[:,:8]
    trial=np.empty((b,16,8),int)
    trial[:,:8,::2]=3
    trial[:,:8,1::2]=4*test[:,:,None]
    trial[:,8:,::2]=4*test[:,:,None]+3
    trial[:,8:,1::2]=0
    withhold=r.random(b)<.3
    called=False
    def bill():
        nonlocal called
        require(not called,'paid')
        called=True
        return price(receiver,trial,-sign)
    return (size,first,y0,withhold,second,y,test,trial),bill


def reward(prior,bills):
    test,actual=np.split(np.abs(bills),2,axis=1)
    after=np.where((test==4)|(test==8),test,prior)
    def loss(x):
        return np.minimum(4,abs(actual-x))*.25
    return np.stack([loss(prior)-loss(after),loss(8)-loss(4)],axis=2).astype('f')
