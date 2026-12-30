"""Conventional sparse inversion and active design. Receives no host state."""
import numpy as np
from .path_memory import STATIC,design
from .graph import check


def normalize(rows):
    start,end=rows[0][1],rows[1][1]
    check(abs(end-start)==1000)
    return np.array([(y-start)/(end-start) for w,y in rows])


def lookup(ids,w):
    result=[(int(i),float(v)) for i,v in zip(ids,w) if v>1.e-9]
    return result or [(STATIC,1.)]


def fit_sparse(a,y,ids=None,limit=16,reg=1.e-7,scale=False,prior=None):
    # Active-set NNLS with bounded column additions. A rejected variable
    # may return when the solution on the remaining active face changes.
    ids=np.arange(STATIC) if ids is None else np.asarray(ids)
    x=a[:,ids]
    active=[]
    w=np.empty(0)
    residual=y.copy()
    norm=np.linalg.norm(x,axis=0) if scale else np.ones(len(ids))
    bias=np.ones(len(ids)) if prior is None else prior[ids]
    for _ in range(3*limit):
        score=(x.T@residual)*bias/norm
        score[active]=-np.inf
        j=int(score.argmax())
        if score[j]<1.e-9 or len(active)==min(limit,len(ids)):
            break
        active.append(j)
        w=np.append(w,0)
        while active:
            part=x[:,active]
            z=np.linalg.solve(part.T@part+reg*np.eye(len(active)),part.T@y)
            if z.min()>0:
                w=z
                break
            ix=z<=0
            alpha=np.min(w[ix]/np.maximum(w[ix]-z[ix],1.e-16))
            w+=alpha*(z-w)
            keep=w>1.e-10
            active=[j for j,k in zip(active,keep) if k]
            w=w[keep]
        residual=y-x[:,active]@w
    return lookup(ids[active],w)


def vector(spec):
    v=np.zeros(STATIC+1)
    for i,w in spec:
        v[i]+=w
    return v/v.sum()


def admissible(a,y):
    if np.max(abs(a[:,-1]-y))<=.000501:
        return 'static'
    return 'unknown'


def fit(a,y,name,mode=None):
    static=[(STATIC,1.)]
    if name=='start' or admissible(a,y)=='static':
        return static
    ids=np.arange(STATIC)
    if mode=='snap':
        ids=ids[:468]
    elif mode=='slide':
        ids=ids[468:]
    if name=='library':
        return fit_sparse(a,y,np.linspace(0,STATIC-1,16,dtype=int))
    if name=='random':
        return fit_sparse(a,y,np.random.default_rng(227).choice(ids,16,replace=False))
    if name=='separate':
        options=[fit_sparse(a,y,j,reg=reg,scale=True) for j in
                (np.arange(468),np.arange(468,STATIC)) for reg in (1.e-6,.008)]
        return min(options,key=lambda z:np.mean((a@vector(z)-y)**2))
    if name=='ridge':
        x=a[:,ids]
        w=x.T@np.linalg.solve(x@x.T+.01*np.eye(len(y)),y)
        order=np.argsort(-w,kind='stable')[:16]
        return fit_sparse(a,y,ids[order],reg=.001)
    return fit_sparse(a,y,ids,scale=(name=='omp'),reg=.001 if name=='omp' else 1.e-7)


def choose(a,y,offers,mode=None):
    # Prediction disagreement plus regularized conditional variance.
    ids=np.arange(STATIC)
    if mode=='snap':
        ids=ids[:468]
    elif mode=='slide':
        ids=ids[468:]
    x=a[:,ids]
    z=offers[:,ids]
    gram=x@x.T+.005*np.eye(len(x))
    proj=z@x.T
    post=(z*z).sum(1)-(proj*np.linalg.solve(gram,proj.T).T).sum(1)
    candidates=[fit_sparse(a,y,ids,reg=r,scale=s) for r,s in ((1.e-6,False),(.001,True),(.1,True))]
    forecasts=np.stack([offers@vector(c) for c in candidates])
    score=post/len(ids)+forecasts.var(0)
    return score,forecasts,candidates


def collect(initial,menu,ask,policy):
    rows=list(initial)
    history=[]
    x=design([w for w,v in rows])
    mode=None
    cost=x.size
    for step in range(30):
        m=menu[step]
        opts=design(m)
        cost+=opts.size
        y=normalize(rows)
        values,votes,programs=choose(x,y,opts,mode)
        idx=step%4 if policy=='blind' else int(values.argmax())
        if policy=='special' and step==0:
            m=[[[0,1]]*3+[[24,1],[0,1],[1,1]]]
            opts=design(m)
            cost+=opts.size
            values,votes,programs=choose(x,y,opts,mode)
            idx=0
        word=m[idx]
        history.append(dict(choice=idx,pred=votes[:,idx].tolist(),value=float(values[idx]),
                            candidate=programs[0],cost=cost))
        value=ask(word)
        rows.append([word,value])
        x=np.vstack((x,opts[idx]))
        if policy=='special' and step==0:
            v=int(round(normalize(rows)[-1]*1000))
            mode='snap' if v==0 else ('slide' if v>=43 else None)
    return rows,history,mode
