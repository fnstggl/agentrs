"""Learn the value of an observation from past changes to deployed programs."""
import torch


def signals(X,y,offers,available,pred,prob,winner,loss):
    # A deviation with no support in the current data is especially valuable
    # if compatible models also disagree on the consequences of that deviation.
    def leverage(ridge):
        a=torch.cat([X,torch.ones_like(X[:,:1])],1).double()
        b=torch.cat([offers,torch.ones_like(offers[:,:1])],1).double()
        return (b*torch.linalg.solve(a.T@a+ridge*torch.eye(a.shape[1]),b.T).T).sum(1).float()
    def variance(w):
        return (w@(pred-w@pred).square()).clamp_min(0)
    v=variance(prob)
    lev=leverage(.01)
    high=variance((prob+1.e-12).sqrt()/(prob+1.e-12).sqrt().sum())
    low=variance(prob.square()/prob.square().sum())
    mm=pred-prob@pred
    dist=torch.cdist(offers,X)
    center=offers-X.mean(0)
    nearest=dist.amin(1)
    cov=mm.T@(prob[:,None]*mm)
    cov.fill_diagonal_(0.)
    coverage=cov[:,available].square().mean(1)/(v+.001)
    u=mm.abs()
    mae=prob@u
    big=(prob@(u>.1).float())
    features=[v,high,low,mae,big,mm[winner].square(),coverage,
              lev,leverage(1.),nearest,dist.mean(1),center.square().mean(1),
              v*lev,high*lev,(prob@pred-y.mean()).abs()]
    raw=torch.stack(features,1)
    log=(raw+1.e-5).log()
    normalized=(log-log[available].mean(0))/log[available].std(0,unbiased=False).clamp_min(.2)
    # A pair of scale-free interaction terms. Nothing here names a column.
    strength=((lev[available].max()+1).log()/6).clamp(max=1)
    x=torch.cat([normalized,normalized[:,[0,1,7,8]]*strength],1)
    return x,v,lev


class Ask:
    uses_reweighted_predictions=True
    def __init__(self,mode,weights=None,record=False):
        self.mode=mode
        self.weights=weights
        self.record=record
        self.calls=[]

    def __call__(self,X,y,offers,available,pred,prob,winner,loss,z,u,programs,ops,prior):
        x,v,l=signals(X,y,offers,available,pred,prob,winner,loss)
        if self.record:
            self.calls.append((x,available,z,u,y,programs,ops,prior))
        if self.mode=='variance':
            return v
        if self.mode=='geometry':
            return l
        if self.mode=='product':
            return l*v
        if self.mode=='learned':
            return x@self.weights
        raise ValueError(self.mode)
