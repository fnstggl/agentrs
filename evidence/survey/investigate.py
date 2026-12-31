"""Path decisions from measured sign links and the practice utility predictor."""
import sys
from functools import lru_cache
import numpy as np
from .records import FIRST,archive,read,measure,digest,canonical,require
from .links import sites,infer,simple,summary,forecast,pairs
from .port import OPEN,legal,history,prices
from .train import load_net
from .calibrate import confidence,data,LIMITS
from .value import features
from .policy import policies,predict,TRAINED,SCHEDULES


def menu(x):
    n=len(x)
    visited=np.unique(sites(x[2:]))
    rng=np.random.default_rng(503963+n)
    # Select a point of a complete path to make contact, in either direction.
    size=256
    d=rng.integers(4,size=size)
    shape=np.repeat(d[:,None],12,axis=1)
    for i in range(128,size):
        t=int(rng.integers(3,10))
        shape[i,t:]=(d[i]+int(rng.choice([-1,1])))%4
        if i>=224:
            shape[i,-3:]=d[i]
    anchor=rng.choice(visited,size)
    offset=rng.integers(13,size=size)
    offset[::4]=0
    relative=sites(np.column_stack([np.zeros(size,int),shape]))
    at=relative[np.arange(size),offset]
    start=((anchor//24-at//24)%24)*24+(anchor%24-at%24)%24
    paths=np.column_stack([start,shape]).astype(np.int32)
    points=sites(paths)
    require(np.array_equal(points[np.arange(size),offset],anchor),'contact')
    return paths,points,visited


@lru_cache(1)
def model_for(group):
    return load_net(group,'live',10000)


def opening(x,y):
    events=np.argwhere(np.abs(y[2:])==2)
    if len(events):
        i,j=events[0]
        w=x[2+i]
        c=w[1+j]
        u=int(sites([w])[0,j])
        return [u,c,(c+2)%4,c,(c+1)%4,(c+3)%4,(c+2)%4]+[c]*6,dict(
               kind='test',observed=[int(i+2),int(j)],alternatives=[[2,1,1],[2,2,2],[2,1,2]])
    start=int(sites([x[-1]])[0,-1])
    return [start]+[1,3,2,0]*3,dict(kind='cover')


def propose(x,y,s,group):
    n=len(x)
    if n<2:
        return OPEN[n].copy(),dict(kind='rest')
    if n==2:
        return [0]+[0]*12,dict(kind='start')
    blind=s in ('spread','blindpath')
    if blind and n==3:
        return [12]+[1,3,2,0]*3,dict(kind='cover')
    laws={} if blind else infer(x[2:],y[2:])
    if not blind and (n==3 or (len(laws)>1 and np.any(np.abs(y)==2))):
        return opening(x,y)
    paths,points,known=menu(x)
    grid=np.zeros(576,np.int8)
    grid[known]=1
    z=np.zeros(576,np.int16)
    meta=dict(kind=s,menu=digest(paths.tobytes()),size=len(paths),unique=len(np.unique(paths,axis=0)),
              laws=summary(laws))
    control=None if blind else simple(x,y)
    if not blind and control is None:
        require(laws,'no law')
        mode,state=next(iter(laws.items()))
        require(len(state['sizes'])==1 and np.array_equal(np.flatnonzero(state['label']),known),'phase')
        grid=state['label']
        net,h=model_for(group)
        z,score=confidence(net,grid)
        meta.update(mode=mode,prior=h,confidence=digest(z.tobytes()),logits=score)
    h=features(grid.reshape(1,24,24),z.reshape(1,24,24),points[None])[0]
    meta['features']=digest(h.astype(np.float32).tobytes())
    if control or s=='spread':
        # Maximize coverage and prefer isolation from earlier visits.
        utility=-h[:,0]-.1*h[:,3]-.01*h[:,6]
        meta['control']=control
    elif s=='dissent':
        utility=h[:,12]
    else:
        require(s in TRAINED,'method')
        fit=policies()[group]['fits'][s]
        require(digest(canonical(fit['parameters']))==fit['sha'],'policy')
        utility=predict(fit['parameters'],h)
        meta['policy']=fit['sha']
    j=int(np.argmax(utility))
    w=paths[j].tolist()
    meta.update(pick=j,values=utility.tolist())
    if not blind and not control:
        a,b=pairs([w],mode)
        p,q=z[a],z[b]
        from .links import DIST
        tau=np.asarray(data()[group]['live']['tau'])[np.searchsorted(LIMITS,DIST[a,b])]
        changes=np.where((abs(p)==31)|(abs(q)==31),(p>0)!=(q>0),p*q< -tau)
        meta['forecast']=((1+changes[0])*int(y[0][0])).tolist()
    return w,meta


def buy(s,group,ask):
    x,y,log=[],[],[]
    for _ in range(32):
        w,info=propose(x,y,s,group)
        legal(w)
        log.append(dict(before=digest(canonical([x,y,w,info])),work=info))
        y.append(ask(w.copy()))
        x.append(w.copy())
    history(x,y,32)
    return dict(x=x,y=y,log=log,sha=digest(canonical([x,y])),
            prices={str(n):prices(n) for n in (16,32)})


def collect(g,k,s):
    from .host import install,device
    t,c=measure(buy,s,g-FIRST,device(install(g,k)))
    return dict(g=g,k=k,**t,cost=c)


def replay(t,s):
    i=0
    def reply(w):
        nonlocal i
        require(w==t['x'][i],'order')
        i+=1
        return t['y'][i-1].copy()
    z,c=measure(buy,s,t['g']-FIRST,reply)
    require(i==32 and all(canonical(t[k])==canonical(v) for k,v in z.items()),'replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],replay=digest(canonical(z)),actions=0,cost=c)


if __name__=='__main__':
    for s in sys.argv[1:]:
        require(s in SCHEDULES,'buyer')
        archive('tapes-'+s,lambda g,k:collect(g,k,s))
        rows=read('tapes-'+s)
        archive('repeat-'+s,lambda g,k:replay(rows[g,k],s))
