"""Privileged assessment of representation and support separately."""
from functools import lru_cache
import numpy as np
from . import host
from .records import read,archive,measure,require
from .port import columns
from .branch import I,J

DEN=1<<30


@lru_cache(None)
def local(bits):
    table=np.zeros((8,8),np.int64)
    for mask in range(64):
        factor=1
        for k in bits:
            factor*=1 if mask>>k&1 else -1
        for state in range(8):
            nxt=0
            for j in range(3):
                for delta in [0,1]:
                    if state>>j&1 and mask>>(j*2+delta)&1:
                        nxt|=1<<((j+delta)%3)
            table[state,nxt]+=factor
    return table


def coefficient(*indices):
    u=np.eye(8,dtype=np.int64)[7]
    for layer in range(5):
        bits=tuple(j%6 for j in indices if j//6==layer)
        u=u@local(bits)
    return int(u.sum()-2*u[0])


@lru_cache(None)
def truth():
    a,b=np.triu_indices(30,1)
    singles=np.array([coefficient(i) for i in range(30)])
    pairs=np.array([coefficient(i,j) for i,j in zip(a,b)])
    return coefficient(),singles,a,b,pairs


def grade(spec,x,goal,y,h,n,k):
    def compute(batch):
        a=columns(batch)*2-1
        q=(a@spec[1]+spec[0]).reshape(len(batch),-1)
        for i,j,v in spec[2]:
            q+=v*(a[:,i]*a[:,j]).reshape(q.shape)
        if k=='Staged':
            q[:,0]=-1
        return q>=0
    out=compute(goal)
    hfit=int(np.mean(compute(x[:n])!=np.asarray(y[:n]))>.5)
    return dict(fit=hfit,hits=int(((out^hfit)==np.asarray(y[32:])).sum()),known=int(((out^h)==np.asarray(y[32:])).sum()))


def inspect(t,z):
    g,k=t['g'],t['k']
    (m,p),h=host.device(g,k)
    if m==0:
        require(z['spec']==[0,p],'single')
        return dict(g=g,k=k,active=False,sha=z['sha'])
    b,w,a,c,v=truth()
    ids=np.array(p)
    if m==2:
        ids[:12]+=30
    large=np.zeros(60,np.int64)
    large[ids]=w
    groups=[(*sorted((int(ids[i]),int(ids[j]))),int(u)) for i,j,u in zip(a,c,v)]
    top=sorted(groups,key=lambda r:-abs(r[2]))[:24]
    learned=z['spec'][1][3]
    terms={(i,j):u for i,j,u in groups}
    chosen=[(i,j,terms.get((i,j),0)) for i,j,_ in learned]
    actual=np.array([v for _,_,v in chosen])/DEN
    coeff=np.array([v for _,_,v in learned])/z['work']['scale']
    mass=sum((u/DEN)**2 for _,_,u in groups)
    goal=host.goals(g)
    x=np.array(t['x'])
    y=t['y']+host.response([m,p],h,goal).tolist()
    refs={}
    for name,insert in [('main',[]),('located',chosen),('best',top),('dense',groups)]:
        refs[name]={n:grade((b,large,insert),x,goal,y,h,n,k) for n in (16,32)}
    return dict(g=g,k=k,active=True,sha=z['sha'],display=h,refs=refs,
                retained=float(actual@actual),total=mass,top_energy=sum((u/DEN)**2 for _,_,u in top),
                nonzero=int(np.count_nonzero(actual)),correct=int((actual*coeff>0).sum()),
                overlap=sum(abs(u)>=abs(top[-1][2]) for _,_,u in chosen),
                actual=actual.tolist(),learned=coeff.tolist(),sqerr=float(np.sum((coeff-actual)**2)))


if __name__=='__main__':
    for name in ['uniform','design']:
        t=read('buy-'+name)
        u=read('learn-'+name)
        def work(g,k):
            v,c=measure(inspect,t[g,k],u[g,k]['arms']['live'])
            return dict(v,cost=c)
        archive('diagnose-'+name,work)
