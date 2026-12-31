"""Counterfactual reuse of measured Edge paths. No surface labels enter this module."""
import json,sys
import numpy as np
from scipy.ndimage import uniform_filter
from .records import read,path,pack,measure,canonical,commit_once,require,CACHE,digest
from .calibrate import data,confidence,LIMITS
from .practice import schedule
from .train import experience,load_net
from .links import sites

OFFSETS=[(0,j) for j in range(1,9)]+[(j,0) for j in range(1,9)]+[(1,1),(1,-1)]
BLIND=12


def features(grid,score,paths):
    """Site features integrated in path order. First twelve independent of replies."""
    n=len(grid)
    require(paths.shape[0]==n and paths.shape[2]==13,'paths')
    at=np.arange(n)[:,None,None]
    def get(v):
        return v.reshape(n,-1)[at,paths]
    def mean(v,r):
        return uniform_filter(v.astype(float),size=(1,r,r),mode='wrap')
    def agg(v):
        y=get(v)
        return [y.mean(2),y.max(2),y.min(2)]
    observed=grid!=0
    values=[]
    for v in (observed,mean(observed,3),mean(observed,7),mean(observed,11)):
        values.extend(agg(v))
    s=score.astype(float)/31
    u=1.-s*s
    for v in (u,mean(u,3),mean(u,7),mean(s*s,3)-mean(s,3)**2,
              mean(s*s,7)-mean(s,7)**2,np.abs(mean(s,7))):
        values.extend(agg(v))
    y=get(s)
    diff=np.diff(y,axis=2)
    values.extend([np.abs(diff).mean(2),np.abs(diff).max(2),(diff**2).mean(2),y.std(2),
                   np.abs(y.mean(2)),(np.diff(np.sign(y),axis=2)!=0).mean(2)])
    return np.stack(values,axis=2)


def objective(full,z,cut):
    # Count equally the target comparisons observable by transitive closure.
    hits=np.zeros(z.shape[:2],np.int64)
    count=np.zeros(len(full),np.int64)
    for dy,dx in OFFSETS:
        w=np.roll(z,(dy,dx),axis=(2,3))
        t=full*np.roll(full,(dy,dx),axis=(1,2))
        penalty=cut[int(np.searchsorted(LIMITS,dy*dy+dx*dx))]
        p=np.where((abs(z)==31)|(abs(w)==31),(z>0)!=(w>0),z*w< -penalty)
        hits+=((t[:,None]!=0)&(p==(t[:,None]<0))).sum((2,3))
        count+=(t!=0).sum((1,2))
    return hits,count


def branches(group,index,net,threshold):
    a,b,info=experience(group,index)
    x=schedule(group,index)
    require(digest(x.tobytes())==info['orders'],'practice')
    pos=sites(x[:,2:].reshape(-1,13)).reshape(len(x),30,13)
    cap=np.minimum(25,info['caps'])
    full=a+b
    n=len(a)
    batch=np.arange(n)
    measured=np.zeros((n,576),np.int8)
    past=np.arange(30)[None,:]<cap[:,None]
    measured[batch[:,None,None],pos]=1
    require(np.all((measured!=0)==(full.reshape(n,-1)!=0)),'known sites')
    start=np.zeros_like(measured)
    i,j=np.where(past)
    start[i[:,None],pos[i,j]]=1
    require(np.all(start.reshape(a.shape)[np.array(info['caps'])<26]==
                  (a!=0)[np.array(info['caps'])<26]),'initial prefix')
    candidates=pos[batch[:,None],cap[:,None]+np.arange(5)]
    masks=np.repeat(start[:,None,:],10,axis=1)
    for j in range(4):
        masks[batch[:,None],1+j,candidates[:,j]]=1
        masks[batch[:,None],5+j,candidates[:,j]]=1
    for j in range(5,10):
        masks[batch[:,None],j,candidates[:,4]]=1
    frames=full[:,None]*masks.reshape(n,10,24,24)
    estimates=np.concatenate([confidence(net,v)[0] for v in
                 np.split(frames.reshape(-1,24,24),20)]).reshape(n,10,24,24)
    f=features(frames[:,0],estimates[:,0],candidates[:,:4])
    hits,count=objective(full,estimates,threshold)
    require((count>0).all() and np.all(hits<=count[:,None]),'objective')
    return dict(index=index,orders=info['orders'],prefix=cap.tolist(),
                sites=digest(frames.tobytes()),forecast=digest(estimates.tobytes()),
                options=digest(candidates.tobytes()),features=f.astype(np.float32).tolist(),
                hits=hits.tolist(),den=count.tolist(),new_actions=0,
                conditional_orders=4+4*2+1)


def group_run(g):
    (net,seal),load=measure(load_net,g,'live',10000)
    ref=data()[g]
    require(seal==ref['weight'],'model')
    out=[]
    root=CACHE/'value'/str(g)
    root.mkdir(exist_ok=True,parents=True)
    for j in range(11):
        p=root/f'{j}.json'
        if not p.exists():
            d,cost=measure(branches,g,j,net,ref['live']['tau'])
            commit_once(p,canonical(dict(d,cost=cost)))
        out.append(json.loads(p.read_bytes()))
    return dict(group=g,load=load,prior=seal,blocks=out)


if __name__=='__main__':
    if len(sys.argv)>1:
        for g in map(int,sys.argv[1:]):
            p=CACHE/f'value-{g}.json'
            if not p.exists():
                commit_once(p,canonical(group_run(g)))
            print(g,flush=True)
    else:
        rows=[json.loads((CACHE/f'value-{g}.json').read_bytes()) for g in range(8)]
        require([t['group'] for t in rows]==list(range(8)),'groups')
        commit_once(path('value'),pack(rows))
