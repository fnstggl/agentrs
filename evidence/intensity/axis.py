"""One conditional branch proposal distribution. No installation metadata."""
import numpy as np
from .inverse import ATOM

W=160.
WIDTH=18


def basis(x,atoms=ATOM):
    """x is batch x orders x ticks x inputs. Build every legal delayed argument."""
    columns=[]
    for m,d in atoms:
        p=x.reshape(len(x),-1,12)
        r=np.zeros_like(x)
        if d:
            r[:,:,d:]=x[:,:,:-d]
        r=r.reshape(p.shape)
        z=p-r if m==2 else p+r if m==3 else p
        columns.append([z,r if m==1 else np.zeros_like(p)])
    a,b=np.array(columns,dtype=float).transpose(1,2,0,3,4)
    return a,b


def response(a,b,w):
    return (a@w.swapaxes(-1,-2))**2+(b@w.swapaxes(-1,-2))**2


def relax(a,b,y,steps=7):
    # One rank-one fit per possible edit. The two unknown output scales
    # of a full device are deliberately unavailable here.
    v=y-y.mean(-1,keepdims=True)
    # Use the known silent opening as the baseline, never a future order.
    sign=np.where(y.mean(-1,keepdims=True)>=y[:,:,:15].mean(-1,keepdims=True),1.,-1.)
    target=v*sign
    z=target[:,:,:,None]/target.shape[-1]
    h=a.swapaxes(-1,-2)@(z*a)+b.swapaxes(-1,-2)@(z*b)
    w=np.linalg.eigh(h)[1][...,-1:]*15
    damping=np.full(w.shape[:2],.09)
    for _ in range(steps):
        u,r=a@w,b@w
        f=(u*u+r*r)[...,0]
        e=f-f.mean(-1,keepdims=True)-target
        j=2*(a*u+b*r)
        j-=j.mean(-2,keepdims=True)
        t=j.swapaxes(-2,-1)
        mat=t@j
        diag=mat.trace(axis1=-2,axis2=-1)/12
        mat[...,np.arange(12),np.arange(12)]+=(damping*diag+30)[...,None]
        step=np.linalg.solve(mat,t@e[...,None])
        test=np.clip(w-step,-10.,10.)
        g=((a@test)**2+(b@test)**2)[...,0]
        e2=g-g.mean(-1,keepdims=True)-target
        ok=(e2*e2).sum(-1)<(e*e).sum(-1)
        w=np.where(ok[...,None,None],test,w)
        damping=np.clip(damping*np.where(ok,.4,5.),.0001,10.)
    return w[...,0]


def moves(w):
    scales=np.linspace(.78,1.24,9)
    z=w[:,:,None,:]*scales[None,None,:,None]
    options=np.rint(z).clip(-8,8)
    i=((options-z)**2).sum(-1).argmin(axis=2)
    center=np.take_along_axis(options,i[:,:,None,None],axis=2)
    adj=np.concatenate((np.eye(12),-np.eye(12)),axis=0)
    return np.concatenate((options,np.clip(center+adj,-8,8)),axis=2)


def describe(a,b,y,w,proposal):
    # No fitted data from a second path, evaluation or time beyond prefix.
    f=response(a,b,proposal)
    mu=f.mean(2)
    f-=mu[:,:,None]
    scale=(f*f).sum(2)
    signal=y-y.mean(-1,keepdims=True)
    corr=np.einsum('bmtj,bt->bmj',f,signal[:,0])
    gain=corr/np.maximum(1e-10,scale)
    bias=y.mean(-1,keepdims=True)-gain*mu
    err=signal[...,None]-f*gain[:,:,None]
    risk=(err*err).mean(2)/W**2
    ss=np.log1p(risk)
    low=ss.min((1,2),keepdims=True)
    data=[]
    def add(v):
        data.append(np.broadcast_to(v,ss.shape))
    add(ss)
    add(ss-low)
    add(ss-ss.min(2,keepdims=True))
    add((np.abs(err)/W).mean(2))
    add((abs(err)<=W).mean(2))
    add(np.abs(gain))
    add(np.abs(bias)/240.)
    add(np.sqrt(scale/f.shape[2])/640)
    add(mu/640)
    add(np.max(abs(proposal),axis=-1)/8)
    add((proposal**2).mean(-1)/32)
    add((proposal==0).mean(-1))
    add((abs(proposal)==8).mean(-1))
    # Compare the proposed input wiring to the continuous relaxation.
    delta=proposal*np.sqrt(np.abs(gain))[...,None]-w[:,:,None]
    add((delta**2).mean(-1))
    add(abs(delta).max(-1))
    add((np.abs(delta)>.5).mean(-1))
    add(np.sqrt((signal**2).mean(-1,keepdims=True))/640.)
    add(np.sqrt(128/y.shape[-1]))
    descriptors=np.stack(data,axis=-1).clip(-10,10)
    assert descriptors.shape[-1]==WIDTH
    return descriptors,risk,bias,gain


def propose(x,y,atoms=ATOM):
    a,b=basis(x,atoms)
    t=np.asarray(y,dtype=float).reshape(len(x),1,-1)
    w=relax(a,b,t)
    p=moves(w)
    return p,describe(a,b,t,w,p)


def practice(x,y):
    p,(feat,risk,bias,gain)=propose(x[:,:16],y[:,:16])
    a,b=basis(x[:,16:])
    test=response(a,b,p)
    resid=(test*gain[:,:,None]+bias[:,:,None]-y[:,None,16:].reshape(len(x),1,-1,1))/W
    later=(resid*resid).mean(2)
    return feat,np.log1p(later),risk
