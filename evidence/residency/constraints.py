"""Exact trace likelihood on integer footprints for a fixed candidate eviction update."""
import numpy as np
from .records import require


def controls(x,y):
    x=np.asarray(x)
    target=np.asarray(y)^y[0][0]
    loss=[]
    for m in range(2):
        ans=np.zeros_like(x)
        ans[:,m+1:]=x[:,m+1:]==x[:,:-1-m]
        loss.append(int(np.count_nonzero(ans!=target)))
    return loss


def extract(x,y,mode):
    require(mode in (2,3) and 0<len(x)==len(y)<=32,'trace')
    checks=[]
    hard=0
    h=y[0][0]
    for j,(word,reply) in enumerate(zip(x,y,strict=True)):
        recent=[]
        for key,r in zip(word,reply,strict=True):
            hit=r^h
            if key in recent:
                tail=recent[:recent.index(key)+1]
                if len(tail)<=2:
                    hard+=1-hit
                else:
                    checks.append([j,hit,*tail,*([20]*(4-len(tail)))])
                if mode==3:
                    recent.remove(key)
            elif hit:
                hard+=1
            if mode==3 or not hit:
                recent=([key]+recent)[:4]
    return np.asarray(checks,dtype=np.int32).reshape(-1,6),hard


class Evidence:
    def __init__(self,x,y,m):
        self.mode=m
        self.n=len(x)
        self.checks,self.hard=extract(x,y,m)
        self.parts=[]
        for hit in (0,1):
            v=self.checks[self.checks[:,1]==hit]
            idx,offset=np.unique(v[:,0],return_index=True)
            self.parts.append((idx,offset,v[:,2:].T))
        self.calls=0

    def interval(self,bank):
        require(bank.ndim==2 and bank.shape[1]==20,'bank')
        size=len(bank)
        self.calls+=size
        w=np.zeros((21,size),np.int8)
        w[:20]=bank.T
        lo=np.full((self.n,size),16,np.int8)
        hi=np.full((self.n,size),18,np.int8)
        for hit,(idx,offset,items) in enumerate(self.parts):
            if len(idx):
                a,b,c,d=items
                s=w[a]+w[b]+w[c]+w[d]
                if hit:
                    lo[idx]=np.maximum(16,np.maximum.reduceat(s,offset,axis=0))
                else:
                    hi[idx]=np.minimum(18,np.minimum.reduceat(s,offset,axis=0)-1)
        return lo,hi

    def cost(self,bank):
        lo,hi=self.interval(bank)
        mass=hi-lo+1
        # Feasible candidates ordered by exact product likelihood. A finite
        # distance to the feasible region keeps search moving on contradictions.
        gap=np.maximum(0,1-mass).sum(axis=0)+self.hard
        n1=(mass==1).sum(0)
        n2=(mass==2).sum(0)
        return gap*100+np.log(3)*n1+np.log(1.5)*n2

    def verify(self,w):
        lo,hi=self.interval(np.asarray(w).reshape(1,20))
        mass=np.maximum(0,hi-lo+1)
        return dict(spans=mass.ravel().tolist(),consistent=bool(not self.hard and np.all(mass)),
                    marginal=int(mass.astype(object).prod()) if not self.hard else 0)


def options(x,y):
    obs=[Evidence(x,y,m) for m in (2,3)]
    low=min(s.hard for s in obs)
    require(low==0,'both impossible')
    return [s for s in obs if s.hard==low]
