"""Practice-only simulator. Its complete public return is a noisy response tape."""
import numpy as np
from .records import require

PAIRS=20
TOTAL=20
WIDTH=18
REPEAT=5


def orders(g,offset,count):
    r=np.random.default_rng([910043,g,offset])
    n=16 if (offset//count)%2==0 else 32
    x=r.integers(20,size=(count,n,WIDTH))
    for i in range(count):
        x[i,0]=0
        x[i,1]=1
        t=i%4
        if t==1:
            p=r.random((n-2,20)).argsort(axis=1)
            x[i,2:,:14]=p[:,:14]
            x[i,2:,14:]=p[:,10:14]
        if t==2:
            x[i,2:,2::3]=x[i,2:,0::3]
        if t==3:
            x[i,2:,9:]=x[i,2:,:9]
    return x


def pairs(g,offset,count):
    r=np.random.default_rng([646624,g,offset])
    a=r.integers(20,size=(count,PAIRS))
    b=(a+r.integers(1,20,size=(count,PAIRS)))%20
    return np.stack((a,b),axis=2)


def probes(ab):
    a,b=ab.transpose(2,0,1)
    v=np.broadcast_to(np.arange(20),(*a.shape,20))
    others=v[(v!=a[:,:,None])&(v!=b[:,:,None])].reshape(*a.shape,18)
    last=np.concatenate([np.repeat(a[:,:,None],REPEAT,axis=2),others],axis=2)
    return np.stack([np.broadcast_to(x[:,:,None],last.shape) for x in (a,b)]+[last],
                    axis=-1).reshape(len(a),-1,3)


def reply(g,offset,x,phase):
    """Regenerate only in this simulator. No source index or true flag returned."""
    batch,n,length=x.shape
    require(x.max()<20 and x.min()>=0,'tokens')
    d=np.random.default_rng([471490,g,offset])
    key=d.random((batch,20)).argsort(axis=1)
    permit=d.integers(1,31,size=batch)
    sign=d.integers(2,size=batch)
    i=np.arange(batch)[:,None,None]
    q=key[i,x]
    a=q//4
    b=q%4+(q%4>=a)
    ans=np.zeros_like(x,dtype=np.uint8)
    sets=np.zeros((batch,n,5),np.uint8)
    rows=np.arange(5)
    for k in range(length):
        src,dst=a[:,:,k],b[:,:,k]
        mask=(1<<src).astype(np.uint8)
        targets=sets[np.arange(batch)[:,None],np.arange(n),dst]
        conflict=(targets&mask)!=0
        ans[:,:,k]=conflict^sign[:,None]
        repair=conflict&((permit[:,None]>>src)&1).astype(bool)
        retained=np.where(repair,~mask,255).astype(np.uint8)
        sets&=retained[:,:,None]
        insert=((targets&retained)|(1<<dst)).astype(np.uint8)
        use=(~conflict|repair)[:,:,None]&(((sets&mask[:,:,None])!=0)|(rows==src[:,:,None]))
        sets|=use*insert[:,:,None]
    noise=np.random.default_rng([547212,g,offset,phase]).random(x.shape)<.1
    return ans^noise
