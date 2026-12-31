"""Ordinary sufficient statistics for two supplied denial policies."""
import numpy as np
from . import infer,port
from .compile import emit


class Fit:
    def __init__(self):
        self.a=np.zeros((2,13,13),dtype=np.int64)
        self.b=np.zeros((2,13),dtype=np.int64)
        self.c=np.zeros(14,dtype=np.int64)
        self.n=0

    def feed(self,x,y):
        port.history(x,y)
        u,v=np.asarray(x[self.n:]),np.asarray(y[self.n:])
        self.n=len(x)
        np.add.at(self.c,(u//2).ravel(),((u%2*2-1)*v).ravel())
        dot=abs(np.r_[self.c.sum(),self.c.sum()-2*self.c[1:]])
        j=int(dot.argmax())
        # Drop the common squared response term. This is an in-sample criterion.
        loss=25*12*self.n-100*int(dot[j])
        best=[j,[],[],[]]
        for i,denied in enumerate(infer.DENY):
            w=[denied,infer.ACCEPT]
            m=infer.matrix(u,v,w,infer.READ)[:,1:].astype(np.int64)
            self.a[i]+=m.T@m
            self.b[i]+=m.T@v.ravel()
            g=np.linalg.solve(self.a[i]+np.diag([25]+[40]*12),10.*self.b[i])
            g=np.clip(np.rint(g),-2,2).astype(np.int64)
            cost=int(g@self.a[i]@g-20*abs(g@self.b[i]))
            if cost<loss:
                best=[-1,[0]+g.tolist(),w,infer.READ]
                loss=cost
        return emit(best)

    def dump(self):
        return b''.join(a.astype('<i8',copy=False).tobytes()for a in (self.a,self.b,self.c))+bytes([self.n])
