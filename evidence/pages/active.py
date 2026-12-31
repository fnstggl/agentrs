"""Pay for an order that distinguishes current predictions on page history."""
import numpy as np
from . import buy,search,port
from .records import digest,canonical,require


def candidate_words(r):
    x=r.integers(224,size=(48,6))
    u=np.array([r.choice(28,size=6,replace=False)for _ in range(96)])
    y=u*8+np.array([0,7,0,7,0,7])
    z=np.array([buy.law(int(a),int(b))for a,b in u[:32,:2]])
    return np.vstack((x,y,z))


def design(x,y,r):
    a,t,w=search.pool(x,y,24,640,0,33087,True)
    idx,f,p=search.posterior(a,t,x,y,2.)
    p=.75*p+.25/len(p)
    menu=candidate_words(r)
    z=search.simulate(a[idx],menu)^f[:,None,None]
    forecast=.05+.90*np.einsum('i,ijk->jk',p,z)
    score=-(forecast*np.log(forecast)+(1-forecast)*np.log(1-forecast)).sum(1)
    i,j=np.triu_indices(len(idx),1)
    words=np.packbits(z,axis=2)[:,:,0]
    diff=words[i]!=words[j]
    weight=p[i]*p[j]
    chosen=[]
    rec=[]
    for _ in range(4):
        u=score+5*(weight@diff)
        u[chosen]=-np.inf
        k=int(u.argmax())
        weight*=np.where(diff[:,k],.05,1.)
        chosen.append(k)
        rec.append((menu[k].tolist(),dict(index=k,gain=float(score[k]),utility=float(u[k]),
                                         forecast=forecast[k].tolist())))
    return rec,dict(w,step=len(x),members=idx.tolist(),flip=f.tolist(),
                    menu=digest(menu.tobytes()),predictions=digest(words.tobytes()),
                    comparisons=len(menu)*len(i),forecast_ticks=int(z.size+np.size(y)*len(idx)))


def buyer(ask):
    r=np.random.default_rng(33088)
    x,y,events,work=[],[],[],[]
    def request(w,e):
        events.append(dict(e,n=len(x),before=digest(canonical([x,y,w]))))
        x.append(w)
        y.append(ask(w.copy()))
    a,b,c,d=map(int,r.choice(28,size=4,replace=False))
    for u in port.OPEN+[buy.law(a,b),buy.law(c,d)]:
        request(u.copy(),dict(forecast=[.5]*6))
    for j in range(7):
        choices,v=design(x,y,r)
        work.append(v)
        for u,e in choices:
            request(u,e)
    return dict(x=x,y=y,events=events,work=work)
