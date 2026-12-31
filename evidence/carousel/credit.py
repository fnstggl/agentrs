"""Estimate a released program's improvement. No access to a generator or grader."""
import numpy as np
from .edits import SINGLES,PAIRS,EDGE,simulate
from .records import digest,require


def initial(h,b,x,y):
    r=np.random.default_rng([674128,h,b])
    m=len(x)
    a=r.integers(-1,2,size=(m,32,6,7),dtype=np.int8)
    moves=np.zeros((m,32,2),np.int8)
    pred=(simulate(a,moves,x)+y[:,None,:1]-2)%7
    hits=(pred==y[:,None,:]).sum(2)
    idx=hits.argmax(1)
    candidates=a[np.arange(m),idx][:,None]
    pairs=PAIRS[r.integers(len(PAIRS),size=(m,32))]
    edits=np.concatenate([np.broadcast_to(SINGLES,(m,31,2)),pairs],axis=1)
    return candidates,edits,digest(pred.tobytes()+hits.tobytes()+idx.tobytes())


def calibration(raw,y):
    d=(y[:,None,:]-raw)%7
    votes=np.stack([(d==j).sum(2) for j in range(7)],axis=2)
    return votes.argmax(2).astype(np.int8)


def geometry(edges):
    m,i,j=np.moveaxis(EDGE[edges],-1,0)
    gap=2*(j-i)
    return m,np.minimum(gap,13-gap)/6


def describe(links,a,y):
    # Candidate 0 is no edit, followed by the singles in canonical order.
    # Both one-edge counterfactuals are refitted separately.
    p=y[:,None,:]
    success=a==p
    base=success[:,:1]
    old=a[:,:1]
    change=(a!=old)
    p0=(a-p)%7
    distance=np.minimum(p0,7-p0)
    fit=success.mean(2)
    u,v=links[:,:,0],links[:,:,1]
    g=np.arange(len(links))[:,None]
    ti,di=geometry(u)
    tj,dj=geometry(v)
    ei,ej=EDGE[u][:,:,1:],EDGE[v][:,:,1:]
    share=(ei[:,:,:,None]==ej[:,:,None,:]).any((2,3))&(v>0)
    x1,x2=a[g,u],a[g,v]
    d1,d2=fit[g,u]-fit[:,:1],fit[g,v]-fit[:,:1]
    fields=[np.ones_like(fit),np.broadcast_to(fit[:,:1],fit.shape),fit,fit-fit[:,:1],
            distance.mean(2),change.mean(2),(success&~base).mean(2),(base&~success).mean(2),
            (ti==1).astype(int)+(tj==1),(ti==2).astype(int)+(tj==2),di+dj,
            (ti==2)*di+(tj==2)*dj,(v>0)&(ti==tj),share,
            np.minimum(d1,d2),np.maximum(d1,d2),d1*d2,
            ((x1!=old)&(x2!=old)).mean(2),
            ((a!=x1)&(a!=x2)).mean(2),(((a+old-x1-x2)%7)!=0).mean(2),
            fit-fit[:,:1]-d1-d2]
    for s in (0,1,2):
        gate=((ti==2).astype(int)+(tj==2)==s).astype(float)
        fields.extend([gate*fields[t] for t in (3,5,10,13,19,20)])
    return np.stack(fields,axis=-1).astype('f8')


def proposal(tables,links,x,y):
    raw=simulate(tables,links,x)
    rotations=calibration(raw,y)
    a=(raw+rotations[:,:,None])%7
    features=describe(links,a,y)
    return features,rotations,a


def targets(future,reply):
    accuracy=(future==reply[:,None,:]).mean(2)
    return accuracy-accuracy[:,:1]


def accumulate(stats,f,t,swap):
    values={}
    for name,span in [('joint',slice(31,None)),('single',slice(1,31))]:
        a=f[:,span].reshape(-1,f.shape[-1])
        b=np.column_stack([t[:,span].ravel(),swap[:,span].ravel()])
        prev=stats.get(name)
        update=np.column_stack([a.T@a,a.T@b])
        values[name]=update if prev is None else prev+update
    return values


def coefficients(stats):
    return {k:np.linalg.solve(v[:,:-2]+np.eye(len(v)),v[:,-2:]) for k,v in stats.items()}


def estimates(params,f,links):
    b,n=f.shape[:2]
    m=f@params['single']
    j=f@params['joint']
    g=np.arange(b)[:,None]
    sums=m[g,links[:,:,0],0]+m[g,links[:,:,1],0]
    return dict(learned=j[:,31:,0],exchange=j[:,31:,1],marginal=sums[:,31:],
                paid=f[:,31:,3])


def choose(s):
    # Strictly positive gain required. A tie at zero preserves the starting graph.
    rank=np.column_stack([np.zeros(len(s)),np.round(s,12)])
    j=rank.argmax(1)
    return np.where(j==0,0,j+30)
