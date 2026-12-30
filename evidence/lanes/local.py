"""Conventional direct-code fits for a routing line without inverse shortcuts."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from lab.graph import check

ORIGINAL=[[[i,i+1,0] for i in range(0,8,2)]]
ADJACENT=ORIGINAL[0]


def matchings(free):
    if not free:
        yield []
        return
    i=min(free)
    for j in sorted(free-{i}):
        for rest in matchings(free-{i,j}):
            yield [[i,j,0],*rest]
            yield [[j,i,0],*rest]


def late(stage):
    for i,j in combinations(range(4),2):
        yield [[a,b,int(k in (i,j))] for k,(a,b,_) in enumerate(stage)]


@lru_cache(None)
def library():
    direct=list(matchings(set(range(8))))
    all_stages=direct+[s for z in direct for s in late(z)]
    check(len(direct)==1680 and len(all_stages)==11760)
    return all_stages


def indices(stage):
    units=np.array(stage,dtype=np.int16)
    n=len(units)
    roles=np.zeros((3,n,8),dtype=np.int16)
    for u,v,d in units.transpose(1,2,0):
        rows=np.arange(n)
        roles[0,rows,u]=v
        roles[0,rows,v]=u
        roles[1,rows,v]=1
        roles[2,rows,u]=roles[2,rows,v]=d
    return roles


@lru_cache(None)
def tables():
    return indices(library())


def step(x,mode):
    # x has size [rows,8] or [batch,rows,8].
    partner,high,delay=mode
    peer=np.take_along_axis(x[None] if x.ndim==2 else x,partner[:,None],2)
    return np.where(high[:,None],np.maximum(peer,x),np.minimum(peer,x))


def finish(prior,current,mode):
    partner,high,delay=mode
    a=np.take_along_axis(prior[None] if prior.ndim==2 else prior,partner[:,None],2)
    b=np.take_along_axis(current[None] if current.ndim==2 else current,partner[:,None],2)
    swap=np.where(high[:,None],a>prior,prior>a)
    direct=np.where(high[:,None],np.maximum(current,b),np.minimum(current,b))
    return np.where(delay[:,None],np.where(swap,b,current),direct)


def predict(graph,queries):
    x,y=np.asarray(queries,dtype=np.int16).transpose(1,0,2)
    for r in graph[:-1]:
        m=indices([r])
        x,y=step(x,m)[0],step(y,m)[0]
    return finish(x,y,indices(graph[-1:]))[0]


def cost(values,targets):
    error=np.abs(values-targets)
    return 64*(error>0).sum((1,2))+error.sum((1,2))


def sweep(past,now,target,g,k):
    limit=11760 if k==3 else 1680
    a,b=past,now
    for j in range(3):
        m=tables()[:,:limit] if j==k else indices([g[j]])
        a,b=step(a,m),step(b,m)
    m=tables() if k==3 else indices([g[3]])
    error=cost(finish(a,b,m),target)
    return int(error.argmin()),error


def solve(rows):
    past,now,truth=np.asarray(rows,dtype=np.int16).transpose(1,0,2)
    values=finish(past,now,tables())
    score=cost(values,truth)
    pick=int(score.argmin())
    graphs=dict(start=ORIGINAL,library=[library()[pick]])
    # Both directions of replacement and an independent random initialization.
    rng=np.random.default_rng(610572)
    def random():
        return [library()[int(rng.integers(1680))] for _ in range(3)]+[
               library()[int(rng.integers(11760))]]
    calls=[]
    best=None
    for init in range(3):
        g=random() if init else [ADJACENT]*3+[library()[pick]]
        for k in [3,2,1,0,0,1,2,3]:
            candidate,error=sweep(past,now,truth,g,k)
            g[k]=library()[candidate]
            calls.append([k,candidate,int(error[candidate]),len(error)])
            if error[candidate]==0:
                break
        if best is None or calls[-1][2]<best:
            best=calls[-1][2]
            graphs['local']=g.copy()
    # A common search space without conditional replacements.
    draws=1024
    pool=np.asarray([random() for _ in range(draws)],dtype=np.int16)
    a,b=past,now
    for k in range(3):
        m=indices(pool[:,k])
        a,b=step(a,m),step(b,m)
    errors=cost(finish(a,b,indices(pool[:,3])),truth)
    j=int(errors.argmin())
    graphs['random']=pool[j].tolist()
    check(cost(predict(graphs['local'],[r[:2] for r in rows])[None],truth)[0]==best)
    return graphs,dict(library=pick,lib_loss=int(score[pick]),raw=len(score)+sum(x[3] for x in calls),
                       calls=calls,loss=best,random_draws=draws,random=j,random_loss=int(errors[j]))
