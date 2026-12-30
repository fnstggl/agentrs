"""Observable features for planning a count experiment under a finite model."""
import numpy as np
from lab.graph import check
from . import model,value

TEXT=12
FEATURES=TEXT+4*7+5
REFERENCE=16


def syntax(offers,anchor):
    # No answers, current bank or generator state. All positions cost one.
    x=np.asarray(offers)
    check(x.ndim==2 and x.shape[1]==32)
    w=len(x)
    a=x+193*np.arange(w)[:,None]
    hist=np.bincount(a.ravel(),minlength=w*193).reshape(w,193)[:,:192]
    active=x!=192
    near=active[:,1:]&active[:,:-1]
    overlap=np.bincount(np.asarray(anchor),minlength=193)[:192]
    return np.stack([active.mean(1),near.mean(1),((x[:,:-1]==x[:,1:])&near).mean(1),
        (hist>0).sum(1)/32,(hist==1).sum(1)/32,(hist>3).sum(1)/8,
        hist.max(1)/32,(hist**2).sum(1)/1024,(hist**3).sum(1)/32768,
        ((x[:,1:]//12==x[:,:-1]//12)&near).mean(1),
        ((x[:,1:]%12==x[:,:-1]%12)&near).mean(1),
        np.minimum(hist,overlap).sum(1)/32],axis=1)


def answer(field,mode,words):
    dose,runs=model.counts(field,np.asarray(words))
    return np.where(mode[:,None],runs,dose)


def outcomes(replies,goals,p):
    # Columns 0 and 1 are the blank and the specific next coded offer.
    one=value.measure(replies,goals,p)
    two=value.measure(replies,goals,p,replies[:,1])
    return one,two


def gains(one,two):
    return np.stack([v[2:,6]-v[0,6] for v in (one,two)],axis=1)


def describe(offers,anchor,field,mode,p,reference):
    p=np.asarray(p,float)
    p=p/p.sum()
    x=syntax(offers,anchor)
    probes=[[192]*32,anchor,*offers]
    q=answer(field,mode,probes)
    y=answer(field,mode,reference)
    one,two=outcomes(q,y,p)
    scale=np.asarray([6.,1.,64.,1.,1.,1.,1.])
    blocks=[]
    for v in (one,two):
        blocks+=[v[2:]/scale,np.broadcast_to(v[0]/scale,(len(offers),7))]
    center=p@q[:,2:]
    sd=np.sqrt(np.maximum(0,p@np.square(q[:,2:].astype(float))-center**2))
    context=np.array([np.log2(1/(p@p))/8,p.max(),p@mode])
    z=np.column_stack([x,*blocks,center/32,sd/16,np.broadcast_to(context,(len(x),3))])
    check(z.shape==(len(offers),FEATURES) and np.isfinite(z).all())
    return z.astype('f'),gains(one,two),one[2:,0],q[:,2:]


def edit(word,rng,site):
    # A grouped edit changes all copies of one token or a short interval.
    q=np.asarray(word).copy()
    j=int(rng.integers(32))
    if rng.integers(2):
        q[q==q[j]]=site
    else:
        q[j:j+int(rng.integers(1,9))]=site
    return q.tolist()


def edits(offers,elite,field,p,rng,k):
    mass=np.asarray(p,float)@field[:,:192]
    score=np.maximum(0,mass*(1-mass))+.0001
    sites=rng.choice(192,size=k,p=score/score.sum())
    return [edit(offers[elite[i%len(elite)]],rng,site) for i,site in enumerate(sites)]
