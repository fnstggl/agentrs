"""Separate two-cell practice dispatchers. No assignment or probability leaves the host."""
import numpy as np

BATCH=100


def begin(group,block):
    r=np.random.default_rng([310038,group,block])
    n=16 if int(r.integers(2))==0 else 32
    kind=r.integers(3,size=BATCH)
    gains=r.choice([-2,-1,1,2],size=(BATCH,14))
    gains[:,0]=0
    gains[:,1]=2
    orientation=r.choice([-1,1],size=(BATCH,1))
    a=r.integers(3,size=(BATCH,1))
    b=r.integers(2,size=(BATCH,1))
    x=r.integers(28,size=(BATCH,n,12))
    cover=1+np.argsort(r.random((BATCH,n,13)),axis=2)[:,:,:12]
    cover=2*cover+r.integers(2,size=x.shape)
    x[kind==1]=cover[kind==1]
    repeat=(np.arange(n)-2)%13
    x[kind==2]=2*(repeat+1)[None,:,None]+1
    x[:,0]=1
    x[:,1]=0
    x=x.astype(np.int32)
    def run(words):
        # Reset all orders independently. Slot contents are signed real loads.
        u=r.random(words.shape)
        prev=np.zeros(words.shape[:2],int)
        last=prev.copy()
        y=np.empty_like(words)
        for j in range(12):
            cmd=words[:,:,j]
            direction=2*(cmd%2)-1
            probability=.5+orientation*direction*(2*prev+last)/20
            accepted=u[:,:,j]<probability
            y[:,:,j]=np.where(accepted,1,-1)
            insert=direction*gains[np.arange(BATCH)[:,None],cmd//2]
            deny0=np.where(a==0,0,np.where(a==1,prev,last))
            deny1=np.where(b==0,0,last)
            prev,last=np.where(accepted,insert,deny0),np.where(accepted,prev,deny1)
        return y
    y=run(x)
    def further():
        q=r.integers(28,size=(BATCH,8,12)).astype(np.int32)
        return q,run(q)
    return x,y,further
