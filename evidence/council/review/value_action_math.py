"""Pre-answer payment replay from prefix words and replies only."""
from functools import lru_cache
from itertools import combinations
import math
from random import Random

import numpy as np
import torch

from council.review import pilot_source as s,practice_read as p,synth_ballots as source

METHODS = {'two':('two',10000),'one':('one',10000),'variance':None,'zero':None,
           'few':('two',100),'medium':('two',1000),'exposure':('blind',10000),
           'scramble':('shuffled',10000)}
RATE=26/300


def models(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    priors=p.archive(folder/'smoothed.json.gz')
    values=p.archive(folder/'value_theta.json.gz')
    s.check(len(priors)==len(values)==8,'training histories')
    table={}
    for h,(v,q) in enumerate(zip(priors,values)):
        d=v['models'][0]
        s.check(d['h']==q['h']==v['h']==h and d['variant']=='exceptions' and
                d['sha']==s.digest(d['theta']),'frozen prior')
        terms={ (r['kind'],r['n']):np.asarray(r['coef'],np.float64) for r in q['models'] }
        s.check(len(terms)==len(q['models'])==12 and all(r['h']==h for r in q['models']),
                'coefficient coverage')
        for name,tag in METHODS.items():
            if tag is not None:
                s.check(terms[tag].shape==(20 if name=='exposure' else 88,)
                        and np.isfinite(terms[tag]).all(),'regressor')
        weights={k:torch.tensor(w,dtype=torch.float32) for k,w in d['theta'].items()}
        table[375500+h]=(weights,d['sha'],terms)
    return table,dict(smoothed=s.digest(priors),regressions=s.digest(values))


def fixed():
    r=Random(382612)
    keys=[r.getrandbits(64) for _ in range(30)]
    zero=Random(382613)
    return [(k,zero.randrange(6)) for k in keys]


@lru_cache(None)
def shapes(key):
    r=Random(key)
    rand,permutation,three,pair,six=[s.sample(r,j) for j in (9,24,3,2,6)]
    repeat=[0 if j%2 else pair[(j//2)%2] for j in range(9)]
    tail=[six[r.randrange(6)] for _ in range(9)]
    return rand,permutation,three*3,repeat,tail


def slate(seed,freq,rating):
    sample,order,a,b,c=shapes(seed)
    priority=(lambda j:-int(freq[j])) if rating is None else rating.__getitem__
    return [sample,sorted(sample,key=priority),sorted(order,key=freq.__getitem__)[:9],a,b,c]


def summary(words,freq):
    hits=freq[words]
    hist=np.sort(hits,axis=1)
    features=[np.mean(words==0,axis=1)]
    # Use the repeat count directly for binary identity, avoiding subtraction.
    features.append([(9-len(set(t)))/9 for t in words])
    features.extend(np.mean(words[:,lag:]==words[:,:-lag],axis=1) for lag in (1,2,3))
    features.extend([np.mean(1/(1+hist),axis=1),np.mean(hist==0,axis=1),
                     np.std(np.log1p(hist),axis=1),np.log1p(hits[:,0]),np.log1p(hits[:,-1])])
    return np.column_stack(features)


def prior(snapshot,x,y):
    logits,route=source.forward(snapshot,x,y)
    mat=torch.sigmoid(torch.tensor(logits,dtype=torch.float64)).numpy()
    pi=torch.sigmoid(torch.tensor([route],dtype=torch.float64)).item()
    mat[:,0]=1
    mat[0,:]=0
    np.fill_diagonal(mat,0)
    return mat,pi


def marginal(duel,pi,words):
    """Advance two separate leader distributions, mixing at the readout."""
    states=np.arange(25)
    probs=np.zeros((len(words),25,2))
    ix=np.arange(len(words))
    probs[ix,words[:,0]]=1
    out=np.empty((len(words),8,2))
    for t in range(8):
        old=words[:,t]
        token=words[:,t+1]
        wins=duel[token,:]
        against_previous=duel[token,old,None]
        renewed=(old[:,None]!=states)&(token[:,None]!=states)
        conditional=np.stack([wins,wins+against_previous*renewed*(1-wins)],axis=2)
        mass=(probs*conditional).sum(axis=1)
        out[:,t]=mass
        probs*=1-conditional
        probs[ix,token]+=mass
    s.check(np.max(abs(probs.sum(axis=1)-1))<1.e-12,'conservation')
    out=RATE+(1-2*RATE)*out
    gap=out[:,:,1]-out[:,:,0]
    return out[:,:,0]+pi*gap,(gap**2).mean(axis=1)


def vector(freq,words,n,duel,pi,strength):
    w=np.asarray(words)
    simple=summary(w,freq)
    length=np.log(n)
    if duel is None:
        return np.hstack([simple,simple*length]),None
    pred,gap=marginal(duel,pi,w)
    adj=duel[w[:,1:],w[:,:-1]]
    variance=pred*(1-pred)
    power=strength[w]
    extra=[power.mean(axis=1),power.std(axis=1),power[:,0],power[:,-1],
           np.maximum(power[:,1:]-power[:,:-1],0).mean(axis=1),
           np.mean(adj*(1-adj),axis=1),adj.mean(axis=1),pred.mean(axis=1),
           pred.std(axis=1),variance.mean(axis=1),variance.min(axis=1),gap]
    z=np.column_stack([simple,*extra])
    return np.hstack([z,z*length,z*pi,z*pi*(1-pi)]),pred


def choose(name,u,w,probs,random_pick):
    if name=='zero':
        return [0.]*6,random_pick
    if name=='variance':
        utility=(probs*(1-probs)).sum(axis=1).tolist()
    else:
        utility=(u@w).tolist()
    j=max(range(6),key=utility.__getitem__)
    return utility,j


def differences(values,other,parts):
    points=list(combinations(parts,2))
    geometric=[(values[i]-values[j],other[i]-other[j]) for i,j in points]
    return dict(tied=int(any(v==0 for v,_ in geometric)),
                near=int(any(0<abs(v)<1.e-12 for v,_ in geometric)),
                hidden_tie=int(any(v!=0 and alt==0 for v,alt in geometric)),
                split_tie=int(any(v==0 and alt!=0 for v,alt in geometric)))


def decision(name,model,words,replies,plan,exposed=None,diagnose=False):
    n=len(words)
    s.check(2<=n<=31,'buying prefix')
    seed,random_pick=plan
    counts=np.bincount(s.flatten(words),minlength=25)
    snapshot,sha,table=model
    params=table.get(METHODS[name])
    if name=='exposure':
        matrix=policy=rating=sha=None
    else:
        stop=exposed or n
        s.check(2<=stop<=n and len(replies)==stop,'evidence visibility')
        matrix,policy=prior(snapshot,words[:stop],replies)
        rating=matrix[:,1:].sum(axis=1)/23
    menu=slate(seed,counts,rating)
    inputs,probs=vector(counts,menu,n,matrix,policy,rating)
    utility,j=choose(name,inputs,params,probs,random_pick)
    display=None
    if probs is not None:
        display=(1-probs if p.invert(replies[:2]) else probs).tolist()
    ans=dict(words=menu,utility=utility,chosen=j,forecast=display,
             mode=policy,prior=sha,state=s.digest(inputs.tobytes()),
             weights=None if params is None else s.digest(params.tobytes()))
    diag={}
    if diagnose and rating is not None:
        precise=np.asarray([math.fsum(v[1:])/23 for v in matrix])
        diag.update(differences(rating,precise,menu[0]))
        alt=slate(seed,counts,precise)
        actual=menu[j]
        diag.update(menu_delta=int(alt!=menu),picked_ascending=int(j==1))
        # Re-evaluate all features and ranking on the same visible history.
        z,raw=vector(counts,alt,n,matrix,policy,precise)
        _,pick=choose(name,z,params,raw,random_pick)
        diag.update(index_delta=int(j!=pick),word_delta=int(actual!=alt[pick]))
    return ans,diag
