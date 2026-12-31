"""Pre-reply action features and open-loop forecasts from a fixed duel prior."""
from random import Random
import numpy as np
import torch
from .network import counts,FLOOR
from .records import require


def propose(seed,size):
    r = Random(seed)
    sample = r.sample(range(1,size),9)
    ties = r.sample(range(1,size),size-1)
    triplet = r.sample(range(1,size),3)*3
    a,b = r.sample(range(1,size),2)
    probe = [a,0,b,0,a,0,b,0,a]
    sextet = r.sample(range(1,size),6)
    return sample,ties,triplet,probe,[r.choice(sextet) for _ in range(9)]


def menu(parts,strength,visits,blind=False):
    sample,ties,triplet,probe,small = parts
    ascending = sorted(sample,key=(lambda i:-int(visits[i])) if blind else strength.__getitem__)
    cold = sorted(ties,key=visits.__getitem__)[:9]
    return [sample,ascending,cold,triplet,probe,small]


def frequencies(x,n,size):
    b,t,_ = x.shape
    out = np.zeros((b,size),int)
    np.add.at(out,(np.arange(b)[:,None,None],x),(np.arange(t)[None,:]<n[:,None])[:,:,None])
    return out


def latent(net,x,y,n,size):
    evidence = counts(x,y,size,n)
    with torch.no_grad():
        logits,mode = net(evidence)
        duel = torch.sigmoid(logits.double()).numpy()
        route = torch.sigmoid(mode.double()).numpy()
    duel[:,0,:] = 0
    duel[:,1:,0] = 1
    i = np.arange(size)
    duel[:,i,i] = 0
    return duel,route,duel[:,:,1:].sum(2)/(size-2)


def forecasts(duel,route,w):
    """Each surrogate path carries its policy throughout the word."""
    b,m,t = w.shape
    row = np.arange(b)[:,None,None]
    labels = np.arange(duel.shape[-1])
    leader = (w[:,:,0,None]==labels)[...,None].astype(float)
    predictions = []
    for j in range(1,t):
        c,prev = w[:,:,j,None],w[:,:,j-1,None]
        base = duel[row,c,labels]
        same = c==labels
        alt = np.where(same|(labels==prev),0.,duel[row,c,prev])
        accept = np.stack((base,base+alt*(1-base)),-1)
        q = (leader*accept).sum(2)
        predictions.append(q)
        leader = leader*(1-accept)+same[...,None]*q[:,:,None]
    per_mode = np.stack(predictions,2)
    rates = FLOOR+(1-2*FLOOR)*per_mode
    marginal = rates[...,0]+route[:,None,None]*(rates[...,1]-rates[...,0])
    return marginal,rates


def geometry(w,visits,n):
    row = np.arange(len(w))[:,None,None]
    freq = visits[row,w]
    ordered = np.sort(freq,axis=-1)
    equal = w[:,:,:,None]==w[:,:,None,:]
    repeated = np.tril(equal,-1).any(-1)
    return np.stack([(w==0).mean(2),repeated.mean(2),(w[:,:,1:]==w[:,:,:-1]).mean(2),
                     (w[:,:,2:]==w[:,:,:-2]).mean(2),(w[:,:,3:]==w[:,:,:-3]).mean(2),
                     (1/(1+ordered)).mean(2),(freq==0).mean(2),np.log1p(ordered).std(2),
                     np.log1p(freq[:,:,0]),np.log1p(freq[:,:,-1])],-1)


def features(w,visits,n,prior=None):
    """With no prior the score has no access to displayed observations."""
    base = geometry(w,visits,n)
    length = np.log(n)[:,None,None]
    if prior is None:
        return np.concatenate((base,base*length),-1),None
    duel,route,strength = prior
    marginal,conditional = forecasts(duel,route,w)
    row = np.arange(len(w))[:,None,None]
    s = strength[row,w]
    adj = duel[row,w[:,:,1:],w[:,:,:-1]]
    z = marginal*(1-marginal)
    values = np.stack((s.mean(2),s.std(2),s[:,:,0],s[:,:,-1],np.diff(s,axis=2).clip(0).mean(2),
                       (adj*(1-adj)).mean(2),adj.mean(2),marginal.mean(2),
                       marginal.std(2),z.mean(2),z.min(2),
                       ((conditional[...,1]-conditional[...,0])**2).mean(2)),-1)
    full = np.concatenate((base,values),-1)
    p = route[:,None,None]
    return np.concatenate((full,full*length,full*p,full*p*(1-p)),-1),marginal


def score(prior,words,bits,sign):
    prob,_ = forecasts(*prior[:2],words)
    actual = bits^sign[:,None,None]
    return 1-((actual-prob)**2).mean((1,2))
