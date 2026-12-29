"""Imagine an outcome, rerun the joint program decision, and price the change.

Only paid labels, the initial candidate beam and visible offer features enter
the simulator. It cannot see future replies or evaluator inputs.
"""
import torch
from . import refine as F


def revision(z, y, u, ids, replies, logprior):
    """All K programs refit to each hypothetical observation.

    z: K by n observed outputs before fitting. u: K by m available
    outputs. ids and replies: parallel arrays of length H. Centered
    sufficient statistics give H by K updated affine fits. Return one
    winner per branch using the production criterion on the remaining
    offers, plus fitted slopes and intercepts. Same .03 ridge as refine.
    """
    if u.shape[1]<2:
        raise ValueError('need a comparison offer')
    n=y.numel()
    center=z.mean(1)
    dz=z-center[:,None]
    dy=y-y.mean()
    xt=u[:,ids].T-center
    yt=replies[:,None]-y.mean()
    k=n/(n+1)
    cxy=dz@dy+k*xt*yt
    cxx=dz.square().sum(1)+k*xt.square()
    cyy=dy.square().sum()+k*yt.square()
    a=cxy/(cxx+.03)
    b=y.mean()+yt/(n+1)-a*(center+xt/(n+1))
    loss=(cyy-a*cxy).clamp_min(0)
    temp=(1.6*loss.amin(1,keepdim=True)/(n-1)).clamp_min(.005)
    p=(logprior-loss/temp).softmax(1)
    mu=(p*a)@u+(p*b).sum(1,keepdim=True)
    # Sum squared distances from the predictive mean, excluding the
    # newly purchased offer. No H by K by m tensor is necessary.
    gap=b-mu.mean(1,keepdim=True)
    risk=(a.square()*u.square().sum(1)
          +2*a*(b*u.sum(1)-mu@u.T)
          +u.shape[1]*(gap.square()+mu.var(1,unbiased=False,keepdim=True))
          -(a*u[:,ids].T+b-mu.gather(1,ids[:,None])).square())/(u.shape[1]-1)
    pick=(risk+loss/(n+1)).argmin(1)
    row=torch.arange(len(ids))
    return pick,a[row,pick],b[row,pick]


def precise(z,y,u,answers,lp,belief=None):
    # Match the exact per-offer operations, reductions and ordering of future().
    full=[]
    for j in range(len(answers)):
        zz=torch.cat([z,u[:,j,None]],1)
        yy=torch.cat([y,answers[j,None]])
        loss,a,b=F.A.fit(zz,yy,.03)
        temp=max(.005,1.6*float(loss.min())/(len(yy)-2))
        prob=(-loss/temp+lp).softmax(0)
        if belief is not None:
            belief.append(prob)
        pred=a*u+b
        keep=torch.arange(len(answers))!=j
        risk=(pred[:,keep]-(prob@pred)[keep]).square().mean(1)
        s=int((risk+loss/len(yy)).argmin())
        full.append((s,a[s,0],b[s,0]))
    c,s,d=zip(*full)
    return torch.tensor(c),torch.stack(s),torch.stack(d)


class Imagine:
    def __init__(self,samples=12,seed=772,criterion='gain',fast=False):
        self.samples=samples
        self.seed=seed
        self.fast=fast
        self.criterion=criterion
        self.calls=[]

    @torch.no_grad()
    def __call__(self,X,y,offers,available,pred,prob,winner,loss,z,u,programs,ops,prior):
        if available.sum()<=1:
            return available.float()
        gen=torch.Generator().manual_seed(self.seed+len(y))
        # Use common hypotheses and disturbances for all potential actions.
        # Probe independent configurations by recombining visible columns.
        probes=torch.stack([v[torch.randperm(len(v),generator=gen)] for v in offers.T],1)
        view=F.render(programs,probes,ops)
        _,slope,bias=F.A.fit(z,y,.03)
        forecast=slope*view+bias
        u=u[:,available]
        ids=torch.arange(u.shape[1])
        t=self.samples
        src=torch.searchsorted(prob.cumsum(0),(torch.arange(t)+.5)/t).clamp_max(len(prob)-1)
        noise=torch.randn(t,generator=gen)*max(.03,(float(loss.min())/max(1,len(y)-2))**.5)
        virtual=pred[src][:,available]+noise[:,None]
        idx=ids.repeat(t)
        lp=prior.log().repeat(len(programs))
        # Exact reproduction of the single-purchase decision is the default.
        # Compressed reductions can flip a nearly tied discrete program.
        if self.criterion=='conditional':
            if self.fast:
                raise ValueError('conditional uses precise refits')
            # Under the model, every imagined answer changes the weights
            # of all worlds. Average their predicted error, holding the
            # original fitted world functions fixed. This differs from
            # scoring a hypothetical reply on its generating world only.
            scores=[]
            norms=forecast.square().mean(1)
            for v in virtual:
                weights=[]
                c,s,d=precise(z,y,u,v,lp,weights)
                q=s[:,None]*view[c]+d[:,None]
                post=torch.stack(weights)
                expected=q.square().mean(1) + post@norms - 2*(q*(post@forecast)).mean(1)
                scores.append(expected)
            result=torch.zeros_like(prob@pred)
            result[available]=-torch.stack(scores).mean(0)
            self.calls.append(dict(score=result[available],fits=len(idx)*len(prob)))
            return result
        if self.fast:
            ans=[revision(z,y,u,j,v,lp) for j,v in zip(idx.split(48),virtual.flatten().split(48))]
        else:
            ans=[precise(z,y,u,v,lp) for v in virtual]
        best,a,b=[torch.cat(q) for q in zip(*ans)]
        post=(a[:,None]*view[best]+b[:,None]).reshape(t,len(ids),-1)
        truth=forecast[src,None,:]
        original=(forecast[winner]-truth).square().mean(-1)
        after=(post-truth).square().mean(-1)
        gain=(original-after).mean(0)
        # How often does this experiment change the hypothesis, even
        # if the predicted change could make the new program worse?
        moves=(best.reshape(t,-1)!=winner).float().mean(0)
        movement=(post-forecast[winner]).square().mean((0,2))
        v=prob@(pred-prob@pred).square()
        record=dict(gain=gain,moves=moves,movement=movement,variance=v[available],
                    fits=len(idx)*len(prob),distinct=len(src.unique()))
        self.calls.append(record)
        result=torch.zeros_like(v)
        result[available]=record[self.criterion]
        return result
