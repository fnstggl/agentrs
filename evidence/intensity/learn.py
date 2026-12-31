"""Learn expected error after a candidate intervention. Train on bought returns."""
import numpy as np
from .axis import WIDTH


def init(g,h=32):
    rng=np.random.default_rng([8448,g])
    return [rng.normal(0,.15,(WIDTH,h)),np.zeros(h),rng.normal(0,.03,(h,1))]


def estimate(f,param):
    w,b,v=param
    return (np.tanh(f@w+b)@v)[...,0]


def gradients(f,t,param):
    w,b,v=param
    a=f.reshape(len(f),-1,WIDTH)
    x=a.reshape(-1,WIDTH)
    y=t.reshape(len(f),-1)
    hidden=np.tanh(x@w+b)
    pred=(hidden@v).reshape(y.shape)
    # Contrast outcomes of interventions on the same data. Give extra
    # weight to axes that still seem competitive on the paid prefix.
    logits=-4*a[...,1]
    p=np.exp(logits-logits.max(1,keepdims=True))
    p=.85*p/p.sum(1,keepdims=True)+.15/y.shape[1]
    e=pred-y
    e-=np.sum(e*p,1,keepdims=True)
    loss=(e*e*p).sum()/len(f)
    output=(2*e*p/len(f)).reshape(-1,1)
    drive=(output@v.T)*(1-hidden**2)
    return float(loss),[x.T@drive,drive.sum(0),hidden.T@output]


def train(f,t,param,m,s,step):
    loss,grad=gradients(f,t,param)
    for w,h,a,b in zip(param,grad,m,s):
        a*=.9
        a+=.1*h
        b*=.999
        b+=.001*h*h
        w-=.007*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
    return loss


def model(g):
    p=init(g)
    return [p]+[[np.zeros_like(x) for x in p] for _ in range(2)]
