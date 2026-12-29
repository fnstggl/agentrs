"""Finite rollouts under one sampled dynamics hypothesis per trajectory.
No environment, evaluator or truth-table import. Model predicts the requested
lamp only. Other lamps remain unobserved in imagination.
"""
from dataclasses import dataclass,replace
import numpy as np
from .adapter import batch
from .core import update,zero
from .heads import predict,learn_predictions
from .schema import require

PRESS,FINISH,SAMPLE,RESET=range(4)


@dataclass(frozen=True)
class Rollout:
    latent:object
    leaves:tuple
    net:float


def branch(model,start,actions,meter,rng,cap):
    latent=model.draw(rng)
    leaves=[(1.,start,0.)]
    attempted=meter.bill().simulations
    for action in actions:
        after=[]
        for weight,state,paid in leaves:
            require(attempted<cap)
            attempted+=1
            meter.add('deployment',simulations=1,calls=1)
            opts=model.outcomes(state,action,latent)
            require(abs(sum(p for p,*_ in opts)-1.)<1e-6)
            for p,nxt,fee in opts:
                require(0<=p<=1 and fee>=0)
                if p:
                    after.append((weight*p,nxt,paid+fee))
        leaves=after
    meter.add('deployment',calls=len(leaves))
    return Rollout(latent,tuple(leaves),sum(p*(model.value(s,latent)-fee) for p,s,fee in leaves))


@dataclass(frozen=True)
class Imagined:
    view:object
    h:np.ndarray
    z:np.ndarray
    initial:tuple


class Model:
    """Approximation for direct binary consoles. Estimate switch effects from
    actual adjacent public observations and train the three latent heads.
    No additive approximation should be assumed exact for a coupled console.
    """
    def __init__(self,w):
        self.w={k:v.copy() for k,v in w.items()}
        self.counts=np.zeros((6,64),int)

    def fit(self,trace,meter,epochs=12,rate=.2):
        # Transition labels are observed setting changes only.
        for frame,nxt in zip(trace.frames,trace.frames[1:]):
            (x,links,_,_),_,a,_,alive,*_=frame
            moved=(x[:,:6,-1,0]!=nxt[0][0][:,:6,-1,0])
            masks=moved@(1<<np.arange(6))
            for i in np.flatnonzero(alive & nxt[4]):
                j=int(a[i].argmax())
                if j<6:
                    self.counts[j,masks[i]]+=1
        h=zero(len(trace.quality))
        samples=[]
        for inputs,last,a,_,alive,_,target in trace.frames:
            h,z,_=update(self.w,h,inputs,last)
            samples.append((h[alive],(a[:,None,:]@z)[alive],target[alive]))
            meter.add('training',calls=len(h))
        state,embed,targets=map(np.concatenate,zip(*samples))
        # Bootstrap members separately at the episode-step level.
        n=len(targets)
        weights=np.stack([np.bincount(np.random.default_rng(j+753).integers(n,size=n),
                                        minlength=n) for j in range(3)],axis=1)
        for _ in range(epochs):
            p,c=predict(self.w,state,embed)
            g={k:np.zeros_like(v) for k,v in self.w.items()}
            residual=((p-targets[:,None,None,:])*weights[:,None,:,None]/n).astype(np.float32)
            learn_predictions(self.w,g,c,residual)
            for name in self.w:
                if name.startswith(('f','out')):
                    self.w[name]-=rate*g[name]
            meter.add('training',calls=n,updates=1)
        return self

    def draw(self,rng):
        effects=[]
        for row in self.counts:
            require(row.sum()>0)
            effects.append(int(rng.choice(64,p=row/row.sum())))
        return int(rng.integers(3)),tuple(effects)

    def start(self,view):
        require(len(view.legal)==9 and [k for k,_ in view.items[:6]]==list(range(6)))
        h,z,_=update(self.w,zero(1),batch([view]))
        return Imagined(view,h,z,tuple(x[-1] for _,x in view.items[:6]))

    def outcomes(self,state,a,latent):
        v=state.view
        require(v.remaining and a in v.legal)
        i=v.legal.index(a)
        member,effects=latent
        post=[]
        for j,(key,row) in enumerate(v.items):
            bit=-1
            if j<6:
                bit=row[-1]
                if a[0]==PRESS:
                    bit^=(effects[a[1][0]]>>j)&1
                if a[0]==RESET:
                    bit=state.initial[j]
            post.append((key,row[:-1]+(bit,)))
        choices=[(1.,-1)]
        if a[0]==SAMPLE:
            prob=float(predict(self.w,state.h,state.z[:,i:i+1])[0][0,0,member,1])
            choices=[(1-prob,0),(prob,1)]
        outcomes=[]
        for p,lamp in choices:
            items=tuple((k,z[:-1]+(lamp,) if k==v.goal.handle else z) for k,z in post)
            nxt=replace(v,items=items,remaining=0 if a[0]==FINISH else v.remaining-1)
            # Retain virtual action slots at the horizon to evaluate committing.
            h,z,_=update(self.w,state.h,batch([nxt]),np.eye(9,dtype=np.float32)[[i]])
            outcomes.append((p,Imagined(nxt,h,z,state.initial),v.prices[i]/1000))
        return outcomes

    def value(self,state,latent):
        member,_=latent
        stop=state.view.legal.index((FINISH,()))
        return float(predict(self.w,state.h,state.z[:,stop:stop+1])[0][0,0,member,3])
