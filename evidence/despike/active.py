"""Intervene where a bank of surviving tree structures still disagrees."""
import numpy as np
from . import port,search
from .records import canonical,digest


def menu(r):
    u=r.integers(8,size=(32,35))
    marks=np.array([0]*13+[1,2,3,4,5,6]+[7]*13)
    for b in (marks,np.repeat(np.arange(8),4)):
        q=np.array([r.permutation(b)for _ in range(32)])
        u=np.vstack((u,np.hstack((q,q[:,:3]))))
    return u


def design(x,y,r,count):
    a,t,w=search.pool(x,y,16,1024,0,93119,True)
    s,flip,p,ix=search.posterior(x,y,a,t,scale=3.)
    p=.7*p+.3/len(s)
    u=menu(r)
    z=search.simulate(s,port.windows(u)).reshape(len(s),len(u),4)
    z=np.where(flip[:,None,None],7-z,z)
    probs=np.stack([np.einsum('i,ijk->jk',p,z==v)for v in range(8)],axis=-1)
    marginal=probs*(.95-.05/7)+.05/7
    gain=-(marginal*np.log(marginal)).sum((1,2))
    chosen=[]
    # Each pair of candidates gets a shrinking bonus for further distinctions.
    untested=np.outer(p,p)
    i,j=np.triu_indices(len(p),1)
    q=(z[i]!=z[j]).any(axis=2)
    rec=[]
    for _ in range(count):
        value=gain+4*(untested[i,j]@q)
        value[chosen]=-np.inf
        k=int(np.argmax(value))
        chosen.append(k)
        untested[i,j]*=np.where(q[:,k],.2,1.)
        rec.append((u[k].tolist(),dict(index=k,forecast=marginal[k].tolist(),
                                      gain=float(gain[k]),utility=float(value[k]))))
    info=dict(w,step=len(x),candidates=ix,forecast=digest(z.tobytes()),
              menu=digest(u.tobytes()),comparisons=len(i)*len(u),prices=int(z.size),
              extra_ticks=len(s)*len(x)*4)
    return rec,info


def buyer(ask):
    r=np.random.default_rng(93120)
    x,y,events,work=[],[],[],[]

    def request(word,event):
        events.append(dict(event,n=len(x),before=digest(canonical([x,y,word]))))
        x.append(word)
        y.append(ask(word.copy()))

    for u in port.OPEN:
        request(u.copy(),dict(forecast=[[.125]*8 for _ in range(4)]))
    for n in (6,10,14,16,20,24,28,32):
        rec,info=design(x,y,r,n-len(x))
        work.append(info)
        for w,log in rec:
            request(w,log)
    return dict(x=x,y=y,events=events,work=work)
