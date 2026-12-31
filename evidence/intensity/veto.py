"""Paired risk of retaining or replacing a fit. No installation features."""
import numpy as np
from .axis import basis,relax,moves,response,W
from .inverse import features
from .port import refit


def describe(f,y,bias,gain):
    # f for all B devices, M placements, T readings and J candidate assignments
    e=(f*gain[:,:,None]+bias[:,:,None]-y[...,None])/W
    e2=e*e
    per=e2.reshape(*e2.shape[:2],-1,8,e2.shape[-1]).mean(axis=3)
    loss=per.mean(2)
    v=[np.log1p(loss),abs(gain),np.sqrt(np.mean(f*f,2))/640,
       np.mean(f,2)/640,abs(bias)/240,abs(e).mean(2),
       (abs(e)<=1).mean(2),np.log1p(per).std(2),
       np.log1p(per.max(2)),np.sqrt(loss)]
    z=np.clip(np.stack(v,axis=-1),0,8)
    return np.concatenate((z,z*z,np.minimum(z,1.)),axis=-1),loss


def samples(x,y):
    a,b=basis(x[:,:16])
    t=y[:,:16].reshape(len(x),1,-1)
    w=relax(a,b,t)
    p=moves(w)
    f=response(a,b,p)
    baseline=response(a,b,w[:,:,None])[...,0]
    # Relaxed axis with smallest centered residual, before integer assignment.
    sign=np.where(t.mean(-1,keepdims=True)>=t[:,:,:15].mean(-1,keepdims=True),1.,-1.)
    e=baseline-sign*t
    best=e.var(-1).argmin(1)
    scales=np.linspace(.78,1.24,9)
    delta=(w[:,:,None,:]*scales[None,None,:,None]-p[:,:,:9])**2
    center=delta.sum(-1).argmin(-1)
    rows=np.arange(len(x))
    ref=(rows,best,center[rows,best])
    mean=f.mean(2)
    u=f-mean[:,:,None]
    gain=np.einsum('bmtj,bt->bmj',u,(t-t.mean(-1,keepdims=True))[:,0])
    gain/=np.maximum((u*u).sum(2),1e-10)
    bias=t.mean(-1,keepdims=True)-mean*gain
    d,l=describe(f,t,bias,gain)
    z=response(*basis(x[:,16:]),p)
    test=y[:,None,16:].reshape(len(x),1,-1,1)
    outcome=(((z*gain[:,:,None]+bias[:,:,None]-test)/W)**2).mean(2)
    r=d-d[ref][:,None,None,:]
    t=outcome-outcome[ref][:,None,None]
    importance=np.exp(-4*(np.log1p(l)-np.log1p(l.min((1,2),keepdims=True))))
    importance=.85*importance/importance.sum((1,2),keepdims=True)+.15/l[0].size
    return r,t,importance,best,center[rows,best]


def profile(x,y,sp):
    f=features(x,sp)
    h=refit(f,y)
    b,*gain=h['h']
    d=[]
    for i in range(2):
        target=np.ravel(y)-f[:,1-i]*gain[1-i]
        z,_=describe(f[:,i].reshape(1,1,-1,1),target.reshape(1,1,-1),
                     np.array([[[b]]]),np.array([[[gain[i]]]]))
        d.append(z.ravel())
    return np.sum(d,axis=0),h['sse']


def select(x,y,left,right,coef):
    u,c=profile(x,y,left)
    v,b=profile(x,y,right)
    z=v-u
    scores={m:float(z@w) for m,w in coef.items()}
    scores['sse']=float((b-c)/(np.size(y)*W**2))
    return {m:(right if yhat<0 else left) for m,yhat in scores.items()},dict(
            left=left,right=right,scores=scores,delta=z.tolist(),before=c,after=b)
