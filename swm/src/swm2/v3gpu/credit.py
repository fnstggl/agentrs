"""Learn how to weigh a computational explanation from subsequent predictive errors.

No graded labels, latent variables, function names or input identities enter
features. Only the prior, observations and predictions on public inputs.
"""
from dataclasses import dataclass
import torch


def features(z, y, a, b, pred, loss):
    n = len(y)
    centered = z - z.mean(1,keepdim=True)
    ss = centered.square().sum(1,keepdim=True) + .03
    leverage = 1./n + centered.square()/ss
    r = z*a + b - y
    # Scale by the residual floor of the best explanation at this prefix.
    # The gap transform leaves a longer tail than exp(-squared error).
    tmp = max(.005,1.6*float(loss.min())/(n-2))
    res = r.square()
    loo = (r/(1-leverage).clamp_min(.001)).square()
    energy = (res.sum(1)/tmp).clamp_min(0.)
    magnitude = a.flatten().abs().clamp_min(.001)
    span = y.std().clamp_min(.05)
    def ln(q):
        return torch.log1p(q.clamp_min(0.))
    return torch.stack((
        ln((loss-loss.min())/tmp), ln(energy), ln(loo.sum(1)/tmp),
        ln(loo.amax(1)/tmp), ln(res.amax(1)/tmp), ln(res.median(1).values*n/tmp),
        magnitude.log().abs(), magnitude.log(), b.flatten().abs(),
        ln((pred.mean(1)-y.mean()).abs()/span), ln(pred.std(1)/span),
        ln((pred-y.mean()).abs().amax(1)/span),
        leverage.amax(1), ss.flatten().log(), ln(n*res.amax(1)/(res.sum(1)+1.e-6))
    ),1).clamp(-12,12)


@dataclass(frozen=True)
class EvidenceRule:
    weights: tuple

    def __call__(self,z,y,a,b,pred,loss,log_prior):
        x = features(z,y,a,b,pred,loss)
        w = x.new_tensor(self.weights)
        if w.shape != (x.shape[1],) or not torch.isfinite(w).all():
            raise ValueError('invalid evidence weights')
        return log_prior + x@w


def learn(records,steps=100):
    # Each record uses a nested context, held-out practice rows and the
    # predictions they induce. Optimize future mixture risk directly.
    x,prior,error = [torch.stack(q) for q in zip(*records)]
    w = torch.zeros(x.shape[-1], requires_grad=True)
    with torch.no_grad():
        w[0] = -2.
    opt = torch.optim.Adam([w],lr=.06)
    log = []
    for i in range(steps+1):
        belief = (prior + (x@w)).softmax(1)
        mse = (belief[:,None]@error).square().mean()
        loss = mse + .00007*w.square().sum()
        if i%20==0:
            log.append([i,float(mse.detach()),float(loss.detach())])
        if i < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    return EvidenceRule(tuple(w.detach().tolist())), log
