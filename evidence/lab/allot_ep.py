"""Tied adjustments to a Gaussian projection update for uncertain comparisons."""
import math
import torch
from torch import nn
from torch.nn import functional as f


class Sites(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(9,20),nn.Tanh(),nn.Linear(20,2))
        nn.init.zeros_(self.transform[2].weight)
        nn.init.zeros_(self.transform[2].bias)
        self.register_buffer('patterns',torch.tensor(
            [[(p>>j)&1 for j in (2,1,0)] for p in range(8)],dtype=torch.float64))
        self.double()

    @staticmethod
    def moments(x,tau,eta):
        xt = x.transpose(1,2)
        identity = torch.eye(16,dtype=x.dtype,device=x.device)[None]
        precision = identity + xt@(x*tau[:,:,None])
        covariance = torch.linalg.inv(precision)
        mean = (covariance@(xt@eta[:,:,None])).squeeze(-1)
        return mean,covariance

    def forward(self,z,prob,steps=6,adjust=True,initial=None):
        batch,num,width,dim = z.shape
        x = z.double().reshape(batch,-1,dim)/4.
        lp = prob.double().clamp(min=1e-24).log()
        if initial is None:
            tau,eta = (x.new_zeros((batch,num*width)) for _ in range(2))
        else:
            tau,eta = (f.pad(t,(0,num*width-t.shape[1])) for t in initial)
        mu,cov = self.moments(x,tau,eta)
        trajectory = []
        for k in range(steps):
            var = ((x@cov)*x).sum(2).clamp(min=1.e-10)
            loc = (x@mu.unsqueeze(-1)).squeeze(-1)
            # Cavity of the one-dimensional site along each measurement.
            gap = (1-var*tau).clamp(min=1.e-8)
            sd = (var/gap).sqrt()
            a = ((loc-var*eta)/gap/sd).clamp(-14.,14.)
            pos,neg = torch.special.log_ndtr(a),torch.special.log_ndtr(-a)
            odds = (pos-neg).view(batch,num,width)
            weights = torch.softmax(lp+odds@self.patterns.T,dim=-1)
            expected = (weights@self.patterns).reshape_as(a)
            density = -.5*a.square()-.5*math.log(2*math.pi)
            change = expected*(density-pos).exp()-(1-expected)*(density-neg).exp()
            shrink = (change*(change+a)).clamp(0,.97)
            log_factor,log_shift = 0.,0.
            if adjust:
                features = torch.stack([a.abs(),sd,change.abs(),change*a,shrink,
                    2*(expected-.5).abs(),var*tau,loc.abs(),torch.full_like(sd,k/steps)],-1)
                adjuster = .7*torch.tanh(self.transform(features))
                log_factor,log_shift = adjuster[...,0].exp(),adjuster[...,1].exp()
            precision = shrink/((1-shrink)*sd.square())
            linear = (change+a*shrink)/((1-shrink)*sd)
            if adjust:
                precision = precision*log_factor
                linear = linear*log_shift
            tau = (tau+precision)*.5
            eta = (eta+linear)*.5
            mu,cov = self.moments(x,tau,eta)
            trajectory.append(mu)
        return torch.stack(trajectory),cov,(tau,eta)


def price_logits(net,z,p,q,steps=6,adjust=True):
    trajectory,cov,_ = net(z,p,steps,adjust)
    x = q.double()/4
    a = (x@trajectory[-1].unsqueeze(2)).squeeze(2)
    var = ((x@cov)*x).sum(2)
    ratio = (a/torch.sqrt(var+.025)).clamp(-10,10)
    return torch.special.log_ndtr(ratio)-torch.special.log_ndtr(-ratio)
