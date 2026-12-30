"""Fit which measurement improves a deployed program, using practice replies only."""
import time
import numpy as np
from random import Random
from .filter_editor import Bank,change,refit,relation,proposals,accepts,build
from .filter_host import charset,device
from .graph import check

def setup(seed,base,group,prior):
    return Bank(base,group,prior,proposals(Random(seed),base,group,80))

def opening(b,answer):
    for j in range(8):
        b.hear(j,answer(b.words[j]))

def design(b,picks):
    # Expected discrimination under an opening-only posterior. No further answers.
    i,w=b.candidates()
    H=b.mask[np.ix_(i,picks)]
    _,labels=np.unique(H,axis=0,return_inverse=True) if picks else (None,np.zeros(len(i),int))
    labels=labels.ravel()
    groups=np.bincount(labels,weights=w)
    left=sorted(set(range(8,len(b.words)))-set(picks))
    R=b.mask[np.ix_(i,left)].astype(float)
    M=np.zeros((len(groups),len(left)))
    np.add.at(M,labels,w[:,None]*R)
    var=(M*(groups[:,None]-M))
    return left,np.column_stack([var.sum(0),(var/groups[:,None]).sum(0)])

def training(seed,n=48):
    start=time.process_time()
    groups=charset(seed)
    jobs=[device(groups,seed*8192+i,'practice') for i in range(n)]
    group,prior=relation([(x,y) for x,y,z in jobs])
    examples=[]
    for i,(base,answer,tests) in enumerate(jobs):
        rng=Random(121+seed*8192+i)
        b=setup(361+seed*8192+i,base,group,prior)
        opening(b,answer)
        # Counterfactual practice: pay for the entire offer pool and 32 tests.
        labels=np.array(list(map(answer,b.words)))
        test=tests(16,b.words)
        true=np.array(list(map(answer,test)))
        moves=np.array([change(group,base,w) for w in test])
        hist=[]
        for t in range(8):
            options=sorted(set(range(8,len(b.words)))-set(hist))
            X,p=b.info(options)
            ixs,w=b.candidates()
            # If no proposed program fits a new reply the solver must reopen.
            conflict=(b.mask[:,options]!=(labels[options]==labels[0])).astype(np.int8)
            loss=b.level[:,None]+conflict
            # Prior breaks ties, independently for every hypothetical answer.
            rank=np.where(loss==loss.min(0),b.logp[:,None],-np.inf)
            chosen=rank.argmax(0)
            ids,inv=np.unique(chosen,return_inverse=True)
            # The anchor is always accepted by the selected conjunction. Both
            # labels must have been seen for the fast orientation below.
            utility=np.zeros(len(options))
            for pick in ids:
                at=np.flatnonzero(chosen==pick)
                g=b.G[pick]
                pred=accepts(g[None,:],moves)[0].astype(int)
                for r in at:
                    got=b.used+[options[r]]
                    hh=refit(g,b.moves[got],labels[got])
                    utility[r]=(np.array(hh)[pred]==true).mean()
            examples.append((X-X.mean(0),utility-utility.mean()))
            pick=rng.choice(options) if t%2==0 else options[X[:,1].argmax()]
            hist.append(pick)
            b.hear(pick,int(labels[pick]))
    X,Y=map(np.concatenate,zip(*examples))
    weights=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@Y)
    return dict(w=weights.tolist(),group=group.astype(int).tolist(),prior=prior.tolist(),
                rows=len(X),cpu=time.process_time()-start,n=n,calls=n*(1+7*8+8+81+32))

def sequence(b,answer,model,mode):
    w=np.array(model['w'])
    hist=[]
    logs=[]
    for step in range(8):
        options=sorted(set(range(8,len(b.words)))-set(hist))
        X,p=b.info(options)
        if mode=='learn':
            score=X@w
        elif mode=='split':
            score=X[:,1]
        elif mode=='field':
            score=X[:,3]
        elif mode=='random':
            score=-np.arange(len(options))
        elif mode=='batch':
            _,D=design(b,hist)
            score=D[:,1]
        elif mode=='blind':
            _,D=design(b,hist)
            score=X@w
            score=(score-score.min()+1.e-6)*D[:,1]/np.maximum(X[:,2],1.e-10)
        else:
            raise ValueError(mode)
        at=np.argmax(score)
        j=options[at]
        i,mass=b.candidates()
        forecasts=b.mask[i,j]
        top=[None if not np.any(forecasts==v) else int(i[np.where(forecasts==v,mass,-1).argmax()]) for v in (False,True)]
        logs.append([int(j),float(p[at]),top,len(i),float(score[at])])
        hist.append(j)
        if mode not in ('blind','batch'):
            b.hear(j,answer(b.words[j]))
    if mode in ('blind','batch'):
        for j in hist:
            b.hear(j,answer(b.words[j]))
    return logs
