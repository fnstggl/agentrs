"""Action-value features for choosing joint measurements after eight solo tests."""
import torch
from torch import nn
from .runoff_writer import forecast
from .graph import check


class Value(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,48),
                                    nn.SiLU(),nn.Linear(48,2))

    def forward(self,x):
        return self.scorer(x)


BLIND = 6


def action_features(result,ix,y,mask,pred):
    weight,cap,_,lag,gain = result
    p = weight.exp()
    eye = torch.eye(8,dtype=torch.bool)
    off = p.masked_fill(eye,0.)
    a,b = ix[8:].T
    m = mask[:,10:].float()
    visits = m@(nn.functional.one_hot(a,8)+nn.functional.one_hot(b,8)).float()
    stage = m.sum(1)[:,None]
    # The blind inputs know only the topology of past interventions and the budget.
    blind = [stage/6,visits[:,a]/4,visits[:,b]/4,m,
             (visits[:,a]+visits[:,b]==0).float(),(visits[:,a]-visits[:,b]).abs()/4]
    solo = y[:,2:10][:,ix[:8,0].argsort()]/gain[:,None]
    pair = off+off.mT
    src,dst = off.sum(2),off.sum(1)
    entropy = -(pair*pair.clamp_min(1.e-8).log()).sum(2)
    i,j = p[:,a,b],p[:,b,a]
    confidence = cap.softmax(-1).amax(-1).mean(-1)
    link = i+j
    fields = [i,j,link,link*(1-link),lag.sigmoid()[:,None],gain.abs()[:,None]-1.,
              (pred[:,10:]/gain[:,None]-25)/10,
              confidence[:,a,b],confidence[:,b,a]]
    for v in ((solo-35)/6,src,dst,entropy,pair.amax(2),p.diagonal(dim1=1,dim2=2)):
        fields.extend([v[:,a],v[:,b]])
    return torch.stack(torch.broadcast_tensors(*(blind+fields)),dim=-1)


def metric(pred,true):
    d = (pred-true).abs()
    return (.75*(d<=2).float()+.25*(1-(d/6).square().clamp_max(1))).mean(-1)


@torch.no_grad()
def branch(net,ix,tables,y,rng):
    # Draw validation, prefix, continuations and four actions without replacement.
    batch = len(y)
    permutation = torch.rand((batch,22),generator=rng).argsort(1)+10
    validate = permutation[:,:6]
    common = permutation[:,6:11]
    candidates = permutation[:,11:15]
    n = torch.randint(0,6,(batch,1),generator=rng)
    before = torch.zeros_like(y,dtype=torch.bool)
    before[:,:10] = True
    before.scatter_(1,common,torch.arange(5)<n)
    future = before.clone().scatter_(1,common,True)
    def take(mask):
        m = mask[:,None,:].expand(-1,4,-1).clone()
        return m.scatter_(2,candidates[:,:,None],True)
    masks = torch.cat((before[:,None,:],take(before),take(future)),dim=1)
    check(not masks.gather(2,validate[:,None].expand(-1,9,-1)).any())
    check((masks[:,5:].sum(-1)==16).all() and (masks[:,1:5].sum(-1)==11+n).all())
    result = net(y,ix,before)
    pred = forecast(result,tables)
    features = action_features(result,ix,y,before,pred)
    selected = features.gather(1,(candidates-10)[:,:,None].expand(-1,-1,features.shape[-1]))
    labels = y.gather(1,validate)
    stop = metric(pred.gather(1,validate),labels)
    after = []
    for m in masks[:,1:].transpose(0,1):
        projected = forecast(net(y,ix,m),tables)
        after.append(metric(projected.gather(1,validate),labels))
    u = torch.stack(after,dim=1)
    # Predict improvement including interaction cost relative to immediately committing.
    delta = torch.stack((u[:,:4]-1/128,u[:,4:]-(6-n)/128),2)-stop[:,None,None]
    return dict(x=selected,y=delta,stop=stop,n=n,actions=candidates,validation=validate,common=common)
