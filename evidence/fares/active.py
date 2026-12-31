"""Distinguish candidate clocks and groupings by their predicted final bills."""
import numpy as np
from . import buy,search,port
from .records import digest,canonical


def candidate_words(r):
    x=r.integers(96,size=(48,8))
    y=[buy.shaped(r.permutation(24),s)for s in ('pairs','star','dense','wide')for _ in range(36)]
    z=[[4*int(ids[q//4])+q%4 for q in (0,4,9,0,4,12,8,0)]
       for ids in (r.permutation(24)for _ in range(48))]
    return np.vstack((x,y,z)).astype('u1')


def design(x,y,r,count):
    a,t,w=search.pool(x,y,24,640,0,63187,True)
    idx,p=search.posterior(a,t,1.25)
    p=.75*p+.25/len(p)
    menu=candidate_words(r)
    z=search.simulate(a[idx],menu)
    v=z+9*np.arange(len(menu))
    hist=np.bincount(v.ravel(),np.repeat(p,len(menu)),minlength=len(menu)*9).reshape(-1,9)
    forecast=.0125+.8875*hist
    score=-(forecast*np.log(forecast)).sum(1)
    i,j=np.triu_indices(len(idx),1)
    diff=z[i]!=z[j]
    weight=p[i]*p[j]
    chosen=[]
    rec=[]
    for _ in range(count):
        u=score+5*(weight@diff)
        u[chosen]=-np.inf
        k=int(u.argmax())
        weight*=np.where(diff[:,k],.05,1.)
        chosen.append(k)
        rec.append((menu[k].tolist(),dict(index=k,gain=float(score[k]),utility=float(u[k]),
                                         magnitude=forecast[k].tolist(),
                                         forecast=int(forecast[k].argmax())*(-1 if min(y)<0 else 1))))
    return rec,dict(w,step=len(x),members=idx.tolist(),mass=p.tolist(),
                    menu=digest(menu.tobytes()),predictions=digest(z.tobytes()),
                    comparisons=len(menu)*len(i),forecast_ticks=int(z.size*8))


def buyer(ask):
    r=np.random.default_rng(63188)
    x,y,events,work=[],[],[],[]
    def request(w,e):
        events.append(dict(e,n=len(x),before=digest(canonical([x,y,w]))))
        x.append(w)
        y.append(ask(w.copy()))
    for u in port.OPEN+[[1]*8]:
        request(u.copy(),dict(forecast=-8 if sum(y)<0 else 8))
    for count in [1]+[4]*7:
        choices,v=design(x,y,r,count)
        work.append(v)
        for u,e in choices:
            request(u,e)
    return dict(x=x,y=y,events=events,work=work)
