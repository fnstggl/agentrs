"""Use positional and history-dependent votes to value opposing choices."""
import numpy as np
from . import search,port
from .records import require,digest

RIDGE=2.e-4
WIDTH=110


def proposals(x,y,future,brief):
    # One bank per installation, all forecasts committed before the next reading.
    a,loss,w=search.pool(x,y,6,96,0,372453,True) if brief else search.pool(x,y)
    ix,flip,r=search.posterior(a,loss,x,y)
    bank=a[ix]
    z=search.simulate(bank,future).reshape(len(ix),-1)^flip[:,None]
    energy=(loss[ix]-4*(bank[:,0]>0)).astype(float)
    energy-=energy[0]
    cold=np.exp(-energy/.34)
    cold/=cold.sum()
    mode=(bank[:,1]>0).astype(float)
    support=np.stack([r,cold,np.full(len(ix),1/len(ix)),r*mode,r*(1-mode)])
    summary=support@z
    scale=float(r@mode)
    profile=np.vstack([summary[:3],summary[3]/max(1.e-10,scale),
                       summary[4]/max(1.e-10,1.-scale),z[0]])
    log=dict(w,ix=ix.tolist(),flip=flip.tolist(),forecast=digest(np.packbits(z).tobytes()),
             ticks=w['ticks']+4*len(ix)*len(x)+int(z.size))
    return bank,z,profile,scale,log


def previous(a):
    return np.concatenate([np.zeros_like(a[:,:,:1]),a[:,:,:-1]],axis=2)


def distance(p,q):
    return (p%16-q%16)**2+(p//16-q//16)**2


def features(x,y,future,profiles,scale):
    # x, y and future have axes installation, order, tick.
    x=x.astype('i4')
    u=future.astype('i4')
    b=len(x)
    row=u.reshape(b,-1)
    before=previous(u).reshape(row.shape)
    paid=x.reshape(b,-1)
    measured=previous(x).reshape(paid.shape)
    orientation=(y[:,:2].sum((1,2))>4).astype('u1')[:,None]
    labels=(y.reshape(b,-1)^orientation)*2.-1
    d=distance(row[:,:,None],paid[:,None,:])
    prior=distance(before[:,:,None],measured[:,None,:])
    h=d+.25*np.minimum(prior,100)
    step=distance(row,before)
    root=distance(row,0)
    def vote(metric,radius):
        weighted=np.exp(-metric/radius)
        sums=weighted.sum(2)
        return (weighted*labels[:,None,:]).sum(2)/(.1+sums),np.tanh(sums*.5)
    v1,c1=vote(d,1.)
    v4,c4=vote(d,7.)
    v9,c9=vote(d,28.)
    hist,ch=vote(h,7.)
    fast,_=vote(h,1.5)
    p,j,w,pos,neg,best=(profiles*2-1).transpose(1,0,2)*(1.-2*orientation)[None]
    pc=previous(p.reshape(u.shape)).reshape(row.shape)
    first=np.broadcast_to(np.arange(row.shape[1])%u.shape[2]==0,row.shape)
    pc=np.where(first,-1.,pc)
    prob=np.broadcast_to(scale[:,None],row.shape)
    # If a whole mode is missing, the conditional vote is undefined.
    pos=np.where(prob>1.e-10,pos,0.)
    neg=np.where(prob<1-1.e-10,neg,0.)
    ones=np.ones(row.shape)
    sep=1.-abs(p)
    edge=np.minimum(7.5-abs(row%16-7.5),7.5-abs(row//16-7.5))
    values=[ones,p,j,w,pos,neg,best,pc,v1,v4,v9,hist,fast,
            np.tanh(labels.mean(1)[:,None])*ones]
    modifiers=[first,prob,np.exp(-step/24),np.exp(-root/35),sep,c1,c4,c9,ch,
               np.exp(-edge/2),abs(pc),abs(v4)]
    a=np.stack(values+modifiers+[v*t for v in (p,w,pc,v1,v4,hist,fast)
                                 for t in modifiers],axis=2)
    require(a.shape==(b,row.shape[1],WIDTH) and np.isfinite(a).all(),'features')
    return a,orientation,profiles[:,0]


def update(stats,features,orientation,p,reply,shuffle):
    t=(reply.reshape(len(reply),-1)^orientation)*2.-1.
    s=np.take_along_axis(t,shuffle,axis=1)
    design=features.reshape(-1,WIDTH)
    # Joint sufficient statistics for direct and permuted feedback.
    labels=np.column_stack([design,t.ravel(),s.ravel()])
    weight=(2*p*(1-p)).clip(min=0).ravel()
    r=stats.copy()
    r[0]+=design.T@(labels*weight[:,None])
    r[1]+=design.T@labels
    return r


def model(stats):
    weights=[]
    for j,col in ((0,0),(1,0),(0,1)):
        a=stats[j]
        r=RIDGE*max(1.,a[0,0])
        weights.append(np.linalg.solve(a[:,:WIDTH]+np.eye(WIDTH)*r,a[:,WIDTH+col]))
    return np.stack(weights)


def initial():
    return np.zeros((2,WIDTH,WIDTH+2))


def predict(features,orientation,weights):
    # Both utility and the estimated difference use displayed-bit orientation.
    if not np.any(weights):
        return np.zeros(features.shape[:2]+(len(weights),))
    return np.clip((features@weights.T)*(1-2.*orientation[:,:,None]),-1,1)


def rank(z,values):
    # Difference in utility equals the probability-weighted signed vote.
    a=((z*2.-1.)@values)/z.shape[1]
    return a.argmax(axis=0),a
