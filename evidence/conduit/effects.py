"""Estimate the improvement of adding signed literals and products to an empty fit."""
import numpy as np
from .records import require

SAMPLE=64


def signs(x,d):
    t=2*((x[...,None]>>np.arange(d))&1)-1
    return np.concatenate((t[:,:,1:],t[:,:,:-1]),axis=-1).reshape(len(x),-1,2*d).astype(float)


def moments(z,r):
    return ((z*r[...,None]).transpose(0,2,1)@z)/z.shape[1]


def evidence(x,y,d):
    h=y[:,:1,:1]
    v=2*(y^h)-1
    z=signs(x,d)
    t=v[:,:,1:].reshape(len(x),-1)
    mean=z.mean(1)
    base=t.mean(1)
    reset=v[:,:,0].mean(1)
    quiet=v[:,:,0].max(1)<0
    a,b=z[:,:,:d],z[:,:,d:]
    # Fit an affine trend in total activation. Never assume a response threshold.
    counts=np.stack((a.sum(-1),b.sum(-1)),axis=2)/np.sqrt(d)
    diff=counts-counts.mean(1,keepdims=True)
    rhs=diff.transpose(0,2,1)@(t-base[:,None])[...,None]
    slope=np.linalg.solve(diff.transpose(0,2,1)@diff+np.eye(2)*5,rhs)[...,0]
    residual=t-base[:,None]-(diff*slope[:,None]).sum(2)
    corr=(z*t[...,None]).mean(1)
    first=(z*residual[...,None]).mean(1)
    spread=counts.std(1)
    global_data=np.column_stack((np.full(len(x),d/6-3.5),base,reset,quiet,
                                 slope,spread,counts.mean(1)))
    past=np.broadcast_to(np.arange(2*d)>=d,mean.shape)
    main=np.stack((past,mean,corr*3,first*5,np.roll(mean,d,1),
                   np.roll(corr,d,1)*3,np.roll(first,d,1)*5),2)
    return global_data,main,moments(z,t),moments(z,residual),moments(z,np.ones_like(t))


def offers(context,ii,jj):
    # ii and jj have shape (batch, offers) and index the two times jointly.
    env,main,raw,res,cov=context
    b,n,h=main.shape
    rows=np.arange(b)[:,None]
    d=n//2
    common=lambda count:np.broadcast_to(env[:,None],(b,count,env.shape[1]))
    singles=np.concatenate((common(n),main),-1)
    a,c=main[rows,ii],main[rows,jj]
    other_i,other_j=(ii+d)%n,(jj+d)%n
    effects=np.stack((cov[rows,ii,jj],raw[rows,ii,jj]*4,res[rows,ii,jj]*8,
                      res[rows,other_i,other_j]*8,
                      (res[rows,other_i,jj]+res[rows,ii,other_j])*4,
                      ii%d==jj%d),-1)
    pairs=np.concatenate((common(ii.shape[1]),a+c,np.abs(a-c),effects),-1)
    return env[:,None],singles,pairs


def draw_pairs(g,start,size,d):
    r=np.random.default_rng([70098,g,start])
    i=r.integers(2*d,size=(size,SAMPLE))
    j=r.integers(2*d-1,size=i.shape)
    j+=j>=i
    return i,j


def targets(x,y,d,ii,jj,h):
    z=signs(x,d)
    t=2*(y^h)[:,:,1:].reshape(len(x),-1)-1
    rows=np.arange(len(x))[:,None]
    return (t.mean(1,keepdims=True),
            (z*t[...,None]).mean(1)*np.sqrt(d),
            moments(z,t)[rows,ii,jj]*d)


def init(g):
    r=np.random.default_rng([480288,g])
    def layer(width):
        return [r.normal(0,.15,(width,24)),np.zeros(24),r.normal(0,.04,(24,1))]
    return layer(10)+layer(17)+layer(30)


def model(g):
    p=init(g)
    return [p]+[[np.zeros_like(x) for x in p] for _ in range(2)]


def network(f,param):
    for i,a in enumerate(f):
        w,b,v=param[3*i:3*i+3]
        flat=a.reshape(-1,a.shape[-1])
        hidden=np.tanh(flat@w+b)
        yield (hidden@v).reshape(a.shape[:2]),hidden


def predict(f,param):
    return tuple(y for y,_ in network(f,param))


def gradients(f,t,param):
    grad=[]
    loss=[]
    for j,(y,hidden) in enumerate(network(f,param)):
        err=y-t[j]
        loss.append(float(np.mean(err**2)))
        output=(2*err/err.size).reshape(-1,1)
        drive=(output@param[3*j+2].T)*(1-hidden**2)
        grad.extend((f[j].reshape(-1,f[j].shape[-1]).T@drive,
                     drive.sum(0),hidden.T@output))
    return loss,grad


def train(f,t,param,m,s,step):
    loss,grad=gradients(f,t,param)
    for w,h,a,b in zip(param,grad,m,s):
        a*=.9
        a+=.1*h
        b*=.999
        b+=.001*h*h
        w-=.004*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
    return loss
