"""Independent 12-role arbitration and value-feature arithmetic."""
from itertools import combinations
from random import Random
import numpy as np
import torch
from council.review import practice_read as paid

RATE = 26/300
check = paid.check


def physical(seed):
    # Oriented edges on unordered pairs, with zero fixed and no loops.
    draw=Random(seed)
    rank=[0]+paid.sample(draw,12)
    extra=draw.getrandbits(1)
    f=paid.LEVELS[draw.randrange(3)]
    m=paid.LEVELS[draw.randrange(3)]
    orientation=draw.getrandbits(1)
    price=(100-f,m) if orientation else (f,100-m)
    reverse=Random(seed+800000)
    cutoff=reverse.randrange(4)*.08
    beats=[0]+[1]*12
    for i,j in combinations(range(1,13),2):
        winner,loser=(i,j) if (rank[i]>rank[j])!=(reverse.random()<cutoff) else (j,i)
        beats[winner]|=1<<loser
    return extra,beats,price


def replies(device,words,noise):
    extra,beats,price=device
    result=[]
    for word in words:
        owner=word[0]
        outputs=[]
        for last,c in zip(word,word[1:]):
            vote=beats[c]
            ok=c!=owner and bool(vote & ((1<<owner)|(extra<<last)))
            outputs.append(int(noise.random()<price[ok]/100))
            if ok:
                owner=c
        result.append(outputs)
    return result


def actions(seed):
    rng=Random(seed)
    base=paid.sample(rng,9)
    ties=paid.sample(rng,12)
    trip=paid.sample(rng,3)*3
    a,z=paid.sample(rng,2)
    subset=paid.sample(rng,6)
    words=[subset[rng.randrange(6)] for _ in range(9)]
    return (base,ties,trip,[a,0,z,0]*2+[a],words)


def estimates(history,weights):
    """Hard counts using only actual rows, never unfilled branches."""
    batch=len(history)
    features=np.zeros((batch,13,13,6),np.float32)
    visits=np.zeros((batch,13),np.int64)
    for i,(x,y) in enumerate(history):
        flip=paid.invert(y)
        visits[i] = np.bincount(np.asarray(x).ravel(),minlength=13)
        for word,answer in zip(x,y,strict=True):
            leader=word[0]
            for j,bit in enumerate(answer):
                prior,c=word[j:j+2]
                yes=bit^flip
                other=int(leader!=prior)
                features[i,c,leader,yes+2*other]+=1
                if other:
                    features[i,c,prior,4+yes]+=1
                if yes:
                    leader=c
    logits,mode=forward(features,weights)
    p=torch.sigmoid(logits.double()).numpy()
    p[:,0,:]=0
    p[:,1:,0]=1
    for j in range(13):
        p[:,j,j]=0
    route=torch.sigmoid(mode.double()).numpy()
    return (p,route,p[:,:,1:].sum(2)/11),visits,features


def forward(raw,weights):
    """Earlier independent float32 replay with batched shapes."""
    data=torch.from_numpy(raw)
    used=(data>0).any(-1)
    seen=(used|used.transpose(1,2)).float()[...,None]
    flags=torch.zeros((*raw.shape[:3],2))
    flags[:,0,:,0]=1
    flags[:,:,0,1]=1
    z=torch.log1p(data)
    def affine(name,t):
        return torch.nn.functional.linear(t,weights[name+'.weight'],weights[name+'.bias'])
    def output(name,t):
        return affine(name+'.2',torch.tanh(affine(name+'.0',t)))[...,0]
    pairs=torch.cat((z,z.swapaxes(1,2),flags),dim=3)
    enc=torch.tanh(affine('embed',pairs))
    context=(enc*seen).sum(2)/(1+seen.sum(2)).sqrt()
    routing=torch.softmax(affine('address',enc)-5*(1-seen),dim=2)
    state=torch.zeros_like(context)
    params=[weights['cell.'+name] for name in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    for _ in range(3):
        msg=torch.cat((context,torch.bmm(routing[...,0],state),
                       torch.bmm(routing[...,1],state)),dim=2)
        state=torch.ops.aten.gru_cell(msg.flatten(0,1),state.flatten(0,1),
                                      *params).reshape_as(context)
    pooled=torch.cat((state[:,0],state[:,1:].mean(1),state[:,1:].amax(1)),dim=-1)
    whole=state.unsqueeze(2).repeat(1,1,state.shape[1],1)
    q=output('duel',torch.cat((whole,whole.swapaxes(1,2),enc),dim=3))
    return q-q.transpose(1,2),output('route',pooled)


def advance(prior,words):
    p,r,_=prior
    words=np.asarray(words)
    count,menu,t=words.shape
    event=words.reshape(-1,t)
    i=np.arange(len(event))
    row=i//menu
    labels=np.arange(p.shape[1])
    def path(appeal):
        owner=np.zeros((len(event),len(labels)))
        owner[i,event[:,0]]=1.
        columns=[]
        for j in range(1,t):
            c,old=event[:,j],event[:,j-1]
            q=p[row,c]
            if appeal:
                alt=p[row,c,old,None]
                q=1-(1-q)*np.where(old[:,None]!=labels,1-alt,1.)
            q[i,c]=0.
            captured=owner*q
            win=captured.sum(1)
            owner-=captured
            owner[i,c]+=win
            columns.append(win)
        check(np.max(np.abs(owner.sum(1)-1))<2e-14,'mass loss')
        return RATE+(1-2*RATE)*np.stack(columns,1).reshape(count,menu,t-1)
    left,right=path(False),path(True)
    mix=(1-r[:,None,None])*left+r[:,None,None]*right
    return mix,left,right


def encode(words,frequency,length,prior=None):
    w=np.asarray(words)
    ix=np.arange(len(w))[:,None,None]
    visits=frequency[ix,w]
    ordered=np.sort(visits,axis=-1)
    logs=np.log1p(ordered)
    duplicates=(np.diff(np.sort(w,axis=2),axis=2)==0).sum(2)/9
    base=[(w==0).mean(2),duplicates]
    base.extend((w[:,:,:-lag]==w[:,:,lag:]).mean(2) for lag in (1,2,3))
    base.extend([(1/(ordered+1)).mean(2),(visits==0).mean(2),
                 np.mean((logs-logs.mean(2,keepdims=True))**2,2)**.5,np.log1p(visits[:,:,0]),np.log1p(visits[:,:,-1])])
    size=np.log(np.asarray(length))[:,None,None]
    if prior is None:
        z=np.stack(base,2)
        return np.concatenate([z,size*z],2),None
    p,r,strength=prior
    g=strength[ix,w]
    pair=p[ix,w[:,:,1:],w[:,:,:-1]]
    mean,direct,appeal=advance(prior,w)
    v=mean*(1-mean)
    base.extend([g.mean(2),g.std(2),g[:,:,0],g[:,:,-1],
                 np.mean(np.maximum(0.,g[:,:,1:]-g[:,:,:-1]),axis=2),
                 (pair*(1-pair)).mean(2),pair.mean(2),
                 mean.mean(2),mean.std(2),v.mean(2),v.min(2),
                 np.mean((appeal-direct)**2,2)])
    z=np.stack(base,2)
    t=r[:,None,None]
    return np.concatenate((z,size*z,t*z,t*(1-t)*z),axis=2),mean


def score(prior,words,answers,flip):
    q=advance(prior,words)[0]
    observed=np.asarray(answers)^np.asarray(flip)[:,None,None]
    return 1-np.sum((observed-q)**2,axis=(1,2))/96
