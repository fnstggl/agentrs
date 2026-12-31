"""Fixed geometry and paid response-adaptive orders."""
from functools import lru_cache
import numpy as np
from .links import infer,simple,sites,DIST,summary
from .records import canonical,digest,require

ROWS=[0,12,6,18,3,15,9,21,1,13,7,19,4,16,10,22,2,14,8,20,5,17,11,23]
START=[[i,0,2,1,3,2,0,3,1,0,0,0,0] for i in (0,300)]


@lru_cache(1)
def fixed():
    rng=np.random.default_rng(455091)
    random=[[int(rng.integers(576))]+rng.integers(4,size=12).tolist() for _ in range(30)]
    strips=[[24*r+c]+[0]*12 for r in ROWS for c in (0,12)]
    return dict(scatter=random,strips=strips)


def menu(x):
    rng=np.random.default_rng(455092+len(x))
    visited=np.unique(sites(x))
    dist=DIST[visited].min(0)
    starts=np.concatenate([rng.integers(576,size=32),rng.choice(visited,32),
                           np.argsort(dist+rng.random(576))[-32:]])
    d=np.arange(96)%4
    shape=np.zeros((96,12),np.int32)
    shape[:]=d[:,None]
    for i in range(96):
        if i%3:
            index=int(rng.integers(3,10))
            shape[i,index:]=(d[i]+int(rng.choice([-1,1])))%4
        if i%3==2:
            shape[i,-3:]=d[i]
    paths=rng.permutation(np.column_stack((starts,shape)))
    p=sites(paths)
    return paths,p,dist,dist[p].sum(1)


def choice(x,y,b):
    n=len(x)
    if b in fixed():
        return fixed()[b][n-2].copy(),{}
    if n<4:
        return START[n-2].copy(),{}
    paths,p,dist,geo=menu(x)
    info=dict(words=paths.tolist(),geometry=geo.tolist())
    value=geo
    if b=='adapt':
        states=infer(x,y)
        info.update(modes=summary(states),control=simple(x,y))
        d=np.abs(y)
        events=np.argwhere(d==2)
        if len(states)==2 and len(events):
            # First observed change away from the launch must involve a boundary.
            i,j=events[0]
            c=int(x[i][j+1])
            start=int(sites([x[i]])[0,j])
            w=[start,c,(c+2)%4]+[c]*10
            info.update(contrast=[int(i),int(j)],forecast=[[2,1],[2,2]])
            return w,info
        if states:
            z=next(iter(states.values()))
            tag=z['comp']
            near=DIST[:,tag>=0].astype(float)
            label=z['label'][tag>=0]
            weights=np.exp(-near/7.)
            # Estimate local sign confidence separately within each observed component.
            code=np.eye(len(z['sizes']))[tag[tag>=0]]
            count=weights@code
            strength=np.abs(weights@(label[:,None]*code))
            uncertain=1.-np.max(strength,1)/(count.sum(1)+.25)
            uncertain[tag>=0]=0
            merges=(code[np.maximum(0,np.searchsorted(np.flatnonzero(tag>=0),p).clip(max=len(code)-1))]
                    *(tag[p]>=0)[:,:,None]).any(1).sum(1)
            bonus=np.maximum(0,merges-1)
            value=uncertain[p].sum(1)+.07*np.sqrt(dist[p]).sum(1)+1.8*bonus
            info.update(uncertain=digest(uncertain.tobytes()),merge=bonus.tolist())
    i=int(value.argmax())
    info.update(scores=value.tolist(),pick=i)
    return paths[i].tolist(),info
