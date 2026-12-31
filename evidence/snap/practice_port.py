"""Independent smaller practice installations. Only query returns cross the port."""
import numpy as np
from . import host,port
from .records import require


def meters(h,b,amount):
    r=np.random.default_rng([45373,h,b])
    p=np.full((amount,6),-1,int)
    c=np.zeros_like(p)
    threshold=np.zeros(amount,int)
    credit=np.zeros(amount,int)
    reversal=r.integers(2,size=(amount,1,1))
    for i in range(amount):
        if r.integers(5)==0:
            threshold[i]=r.integers(4,13)
            p[i,0]=0
        else:
            n=int(r.integers(2,7))
            credit[i]=r.choice([0,4,9])
            p[i,:n],c[i,:n]=np.array(host.handles(r,n)).T
    cursor=0
    def ask(x):
        nonlocal cursor
        require(cursor in (0,16) and x.shape==(amount,16,4) and x.dtype.kind=='i'
                and x.min()>=0 and x.max()<256,'practice order')
        if not cursor:
            require((x[:,:2]==np.array(port.OPEN)).all(),'opening')
        q=x.astype(int)
        last=np.zeros((amount,16),int)
        z=np.empty_like(q)
        for j in range(4):
            t=q[:,:,j,None]
            a=p[:,None,:]
            d=(a%16-t%16)**2+(a//16-t//16)**2
            d-=credit[:,None,None]*(last[:,:,None]==np.arange(6))
            last=np.argmin(np.where(a<0,999,d),axis=-1)
            z[:,:,j]=c[np.arange(amount)[:,None],last]
        z=np.where(threshold[:,None,None],q%16>=threshold[:,None,None],z)
        cursor+=16
        return (z^reversal^(r.random(x.shape)<.05)).astype('u1')
    return ask
