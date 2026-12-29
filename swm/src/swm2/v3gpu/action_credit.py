"""Learn question value from the actual change in the deployed prediction."""
from dataclasses import dataclass
import torch
from .questions import signals


def view(X,y,offers,available,pred,prob,winner,loss,z,u):
    _,var,lev=signals(X,y,offers,available,pred,prob,winner,loss)
    # Contrast disagreement with spread under a broader belief and with
    # the update of the readout if an offered point were supplied.
    p=prob
    mu=p@pred
    diff=pred-mu
    cov=diff.T@(p[:,None]*diff)
    cov.fill_diagonal_(0)
    broad=p.sqrt()/p.sqrt().sum()
    extreme=p@diff.abs()
    centered=z-z.mean(1,True)
    offer=u-z.mean(1,True)
    s=centered.square().sum(1,True)+.03
    h=1./len(y)+offer.square()/s
    # One affine response at this offer also moves predictions elsewhere.
    # Mean squared ridge cross-leverage on OTHER visible candidate inputs.
    n=len(y)
    a=offer/s
    cross=(1./n**2+2*a*offer.mean(1,True)/n+a.square()*offer.square().mean(1,True))
    cross=(cross*len(offers)-h.square()).clamp_min(0)/(len(offers)-1)
    influence=p@(cross/(1+h).square())
    diffuse=broad@(pred-broad@pred).square()
    raw=torch.stack([lev,var,extreme,diffuse,cov.square().mean(1)/(var+.001),
                     p@h,influence,(mu-y.mean()).abs(),diff[winner].abs(),
                     (p@(diff.abs()>.15).float()),(mu-broad@pred).abs()],1)
    f=(raw+1.e-6).log()
    # The first term is the log of the original product, up to a small floor.
    offset=(lev*var).clamp_min(1.e-12).log()
    normalized=(f-f[available].mean(0))/f[available].std(0,unbiased=False).clamp_min(.3)
    return torch.cat([(offset-offset[available].mean())[:,None],normalized],1)


@dataclass
class Buyer:
    weights: tuple
    uses_reweighted_predictions=True

    def __call__(self,X,y,offers,available,pred,prob,winner,loss,z,u,programs,ops,prior):
        x=view(X,y,offers,available,pred,prob,winner,loss,z,u)
        return x@x.new_tensor(self.weights)


def fit(features,cost):
    # Trade off mean regret on the training histories against leaving
    # the initial policy. Row identities and validation labels are excluded.
    relative=(cost-cost.mean(1,True))/(cost.mean(1,True)+.03)
    initial=torch.zeros(features.shape[-1])
    initial[0]=1.
    w=initial.clone().requires_grad_()
    opt=torch.optim.Adam([w],lr=.04)
    for _ in range(120):
        p=(features@w).softmax(1)
        obj=(p*relative).sum(1).mean()+.004*(w-initial).square().sum()
        opt.zero_grad()
        obj.backward()
        opt.step()
    return tuple(w.detach().tolist())
