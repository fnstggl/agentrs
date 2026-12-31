"""Ordinary running sufficient statistics for a fixed two-factor library."""
import numpy as np
from . import port,axis,editor,inverse


class Running:
    def __init__(self):
        rng=np.random.default_rng(771924)
        self.d=np.vstack((np.array([z[2] for z in port.BASE]),rng.integers(-8,9,(46,12))))
        width=13*len(self.d)
        self.g=np.zeros((width,width))
        self.m=np.zeros(width)
        self.p=np.zeros(width)
        self.responses=0.
        self.n=0

    def size(self):
        return self.d.nbytes+self.g.nbytes+self.m.nbytes+self.p.nbytes+16

    def update(self,x,y):
        t=np.ravel(y)
        a,b=axis.basis(port.sensors(x)[None])
        w=np.broadcast_to(self.d,(1,13,len(self.d),12))
        f=axis.response(a,b,w)[0].transpose(0,2,1).reshape(len(self.m),-1)
        self.g+=f@f.T
        self.p+=f@t
        self.m+=f.sum(1)
        self.responses+=t.sum()
        self.n+=len(t)

    def pick(self,x,y):
        g=self.g-np.outer(self.m,self.m)/self.n
        p=self.p-self.m*(self.responses/self.n)
        q=g.diagonal()
        den=np.outer(q,q)-g*g
        num=np.outer(p*p,q)+np.outer(q,p*p)-2*g*np.outer(p,p)
        score=np.divide(num,den,out=np.zeros_like(den),where=den>1e-9)
        i,j=np.unravel_index(int(score.argmax()),score.shape)
        sp=[[*inverse.ATOM[k//len(self.d)],self.d[k%len(self.d)].tolist()] for k in (i,j)]
        return editor.guard(x,y,sp)[0]
