"""A shared scorer predicts relative log reward from completed investigations."""
import numpy as np
from .records import require

MODES=('live','repeat','scramble','blind')
WIDTH=64
SIZE=38*WIDTH
SCALE=np.array([20,16,16,.6,.2,.6,2,.45,1,.5,20,2,2,.05,1,1,1,1])
BIAS=np.array([0,0,0,1,3,1,.4,1,.5,0,0,.5,.4,24,.5,.5,.5,.5])


def features(z,blind=False):
    a=(z-BIAS)*SCALE
    if blind:
        a[...,:13]=0
    return np.concatenate([a,a-a.mean(-2,keepdims=True)],axis=-1)


def initial(group):
    r=np.random.default_rng([209816,group])
    v=r.normal(size=(38,WIDTH))
    v[:36]*=.15
    v[36]*=.05
    v[37]*=.02
    return v


def center(v):
    return v-v.mean(axis=-1,keepdims=True)


def forward(w,a):
    z=np.tanh(a@w[:36]+w[36])
    return center(z@w[37]),z


def objective(w,a,target):
    score,z=forward(w,a)
    error=score-center(target)*40.
    shape=(-1,WIDTH)
    residual=center(error)/error.size
    du=(1-z*z)*residual[...,None]*w[37]
    grad=np.empty_like(w)
    grad[:36]=a.reshape(-1,36).T@du.reshape(shape)
    grad[36]=du.reshape(shape).sum(0)
    grad[37]=residual.ravel()@z.reshape(shape)
    return .5*float(np.mean(error**2)),grad


def update(state,block,z,y):
    # Ten mini-batches per 100 fresh installations.
    w,m,v=state
    require(w.shape==(38,WIDTH) and z.shape==(100,6,36) and y.shape==(100,6),'train shapes')
    loss=0.
    for j in range(10):
        ix=slice(10*j,10*j+10)
        value,g=objective(w,z[ix],y[ix])
        loss+=value
        i=block*10+j+1
        m*=.9
        m+=.1*g
        v*=.999
        v+=.001*g*g
        w-=.002*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1.e-8)
    require(np.isfinite(state).all(),'finite')
    return loss/10


def prepare(group,block,mode,z,y,first):
    if mode=='repeat':
        z,y=first
    if mode=='scramble':
        rng=np.random.default_rng([631822,group,block])
        y=np.take_along_axis(y,rng.random(y.shape).argsort(1),1)
    return features(z,mode=='blind'),y


def predict(theta,z,blind=False):
    return forward(theta,features(z,blind))[0]/40
