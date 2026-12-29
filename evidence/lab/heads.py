"""Masked actor, critic and predictions made at decision time."""
import numpy as np
from .core import H,W,cat,init,matrix,gradient,sigmoid,linear
from .schema import require


def model(seed):
    w=init(seed)
    r=np.random.default_rng(seed+64533)
    for name,m,n in [('queries',H,W),('joint',3*W,W),('score',W,1),('value',H,1)]:
        w[name]=matrix(r,m,n)
        w[name+'_b']=np.zeros(n,np.float32)
    for j in range(3):
        for name,m,n in [('f'+str(j),W+H,W),('out'+str(j),W,4)]:
            w[name]=matrix(r,m,n)
            w[name+'_b']=np.zeros(n,np.float32)
    return w


def act(w,h,z,legal):
    require(legal.any(1).all())
    q=np.tanh(linear(h,w['queries'])+w['queries_b'])
    b=np.broadcast_to(q[:,None,:],z.shape)
    raw=cat(z,b,z*b)
    u=np.tanh(raw@w['joint']+w['joint_b'])
    score=(u@w['score']+w['score_b'])[:,:,0]
    score=np.where(legal,score,-np.inf)
    p=np.exp(score-score.max(axis=1,keepdims=True))
    value=(linear(h,w['value'])+w['value_b'])[:,0]
    return p/p.sum(1,keepdims=True),value,(h,z,q,raw,u)


def actor_backward(w,g,cache,ds,dv):
    h,z,q,raw,u=cache
    dh=gradient(w,g,'value',h,dv[:,None])
    du=gradient(w,g,'score',u,ds[:,:,None])
    dz,dq,db=np.split(gradient(w,g,'joint',raw,du*(1-u*u)),3,axis=-1)
    dquery=(dq+db*z).sum(1)
    dh+=gradient(w,g,'queries',h,dquery*(1-q*q))
    return dh,dz+db*q[:,None,:]


def predict(w,h,z):
    """Three separate models of change, observed high lamp, scaled return and hit."""
    raw=cat(np.broadcast_to(h[:,None,:],z.shape[:2]+(H,)),z)
    hidden=[]
    probs=[]
    for j in '012':
        u=np.tanh(raw@w['f'+j]+w['f'+j+'_b'])
        hidden.append(u)
        probs.append(sigmoid(u@w['out'+j]+w['out'+j+'_b']))
    return np.stack(probs,2),(raw,hidden)


def learn_predictions(w,g,cache,ds):
    raw,hidden=cache
    dr=np.zeros_like(raw)
    for i,j in enumerate('012'):
        u=hidden[i]
        du=gradient(w,g,'out'+j,u,ds[:,:,i])
        dr+=gradient(w,g,'f'+j,raw,du*(1-u*u))
    return dr[:,:,:H].sum(1),dr[:,:,H:]


def forecast(v,i,predictions):
    from .schema import Decision
    f=tuple(tuple(map(float,r.ravel())) for r in predictions[:len(v.legal)])
    return Decision(v.legal[i],f)
