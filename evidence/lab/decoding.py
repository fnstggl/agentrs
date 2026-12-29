"""Held-out linear probes of the frozen *public* state. Offline diagnostics only.
Labels for this analysis come from the host and never enter the buyer or its updates.
"""
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
import json
from .rollout import choice
from .core import zero
from .worlds.bench import Console,press,READ
from .worlds.pairs import twins,motion
from .cost import Meter
from .schema import require


def sample(w,seed,n,hidden,m):
    records=[]
    for j in range(n):
        a,b=twins(seed+j,hidden=False)
        v=Console(a,2).reset()
        records.append((v,a,b))
    _,h,p,_,_=choice(w,[r[0] for r in records],zero(n),None)
    pref=p[:,:6].argmax(1)
    rows=[]
    labels=[]
    buttons=[]
    for i,(v,a,b) in enumerate(records):
        for offset in range(6):
            button=int(pref[i]) if hidden else offset
            buttons.append(button)
            link=motion(tuple((j+offset)%6 for j in range(6))) if hidden else a.movement
            outcomes=[]
            for world in (a,b):
                port=Console(replace(world,movement=link),2)
                require(port.reset()==v)
                post,_=port.step(press(button))
                outcomes.append(port.step(READ)[0])
            rows.append(post)
            labels.append(outcomes[0]!=outcomes[1])
    last=np.eye(9,dtype=np.float32)[buttons]
    _,state,ps,_,_=choice(w,rows,h.repeat(6,0),last)
    # All rows are post-press. No lamp outcomes enter the hidden state.
    y=np.array(labels,dtype=int).reshape(n,6)
    require((y.sum(1)==2).all())
    m.add('verification',calls=7*n,steps=24*n,readings=12*n,fees=420*n)
    return state.astype(float),np.log(ps[:,6].clip(1e-15)/ps[:,8].clip(1e-15)).reshape(n,6),y


def rank(scores,y):
    # Within a fixed board, probability that a useful change outranks a useless one.
    a=scores[y==1].reshape(len(y),2,1)
    b=scores[y==0].reshape(len(y),1,4)
    return float(((a>b)+.5*(a==b)).mean())


def diagnostic(w,seed):
    m=Meter()
    rng=np.random.default_rng(991+seed)
    origin=400000000+seed*1000
    x,margins,y=sample(w,origin,64,True,m)
    stats={}
    for name,flag in (('direct',False),('rotated',True)):
        z,_,u=sample(w,origin+100,128,flag,m)
        center=z.mean(0)
        sd=z.std(0).clip(1e-5)
        a=(z-center)/sd
        b=(x-center)/sd
        # Fix regularization in advance and compare a within-board label shuffle.
        stacked=np.stack((u,np.array([rng.permutation(row) for row in u])),axis=-1)
        coef=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(stacked.reshape(-1,2)-1/3))
        scores=(b@coef).reshape(len(y),6,2)
        stats[name]=[rank(s,y) for s in scores.transpose(2,0,1)]
        m.add('verification',fits=2)
    stats['policy']=rank(margins,y)
    stats['mean_log_odds']=[float(margins[y==k].mean()) for k in (0,1)]
    m.tick('verification')
    return dict(seed=seed,**stats,bill=asdict(m.bill()))


if __name__=='__main__':
    import sys
    for i in range(int(sys.argv[2]),int(sys.argv[3])):
        with np.load(Path(sys.argv[1])/f'policy_{i}_0_10000.npz',allow_pickle=False) as f:
            print(json.dumps(diagnostic(dict(f),i),separators=(',',':')),flush=True)
