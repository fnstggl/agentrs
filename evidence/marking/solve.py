"""Prior-aware scan, small committees and matched fixed controls. No goal inputs."""
import sys
import numpy as np
from lab.integer_batch import run
from .scan import scan,decode
from .logic import choose,expression,lower
from .records import read,archive,canonical,digest,measure,total,require

ARMS=('first','vote','medoid','start','static','random')


def syntax(q,stat):
    return expression((int(q),) if stat else decode(q))


def committee(values,stat):
    k=min(5,len(values))
    ids=[int(values[(2*j+1)*len(values)//(2*k)]) for j in range(k)]
    return ids,[syntax(i,stat) for i in ids]


def medoid(trees):
    x=np.random.default_rng(76223).integers(4096,size=(64,24))
    p=np.stack([run(lower(t),x) for t in trees])
    errors=(p[:,None]!=p[None,:]).sum((1,2,3))
    j=int(np.argmin(errors))
    return trees[j],dict(errors=errors.tolist(),j=j)


def random(n):
    rng=np.random.default_rng(42103+n)
    return expression([int(rng.integers(2)),*rng.permutation(12)[:9].tolist()])


def static(x,y):
    a=np.asarray(x)
    d=(((a[:,:,None]>>np.arange(12))&1)!=np.asarray(y)[:,:,None]).sum((0,1))
    return int(np.minimum(d,a.size-d).argmin())


def fit(x,y):
    (vals,r),cost=measure(scan,x,y)
    stat=bool(r['static'])
    first,prepare=measure(syntax,r['minimum'],stat)
    (ids,trees),collect=measure(committee,vals,stat)
    (median,j),compare=measure(medoid,trees)
    naive,s=measure(static,x,y)
    draw,w=measure(random,len(x))
    options=dict(first=(first,[cost,prepare]),vote=(['vote']+trees,[cost,collect]),
                 medoid=(median,[cost,collect,compare]),start=(0,[]),random=(draw,[w]),static=(naive,[s]))
    arms={}
    for m,(tree,prior) in options.items():
        q,c=measure(choose,tree,x,y)
        if m in ('first','vote','medoid'):
            require(q['head']['errors']==0 and q['head']['flip']==r['flip'],'posterior')
        arms[m]=dict(q,cost=total(*prior,c),release=c)
    return arms,dict(r,prefix=digest(canonical([x,y])),scan=cost,ids=ids,medoid=j,
                     collect=collect,compare=compare)


def unit(t):
    x,y=t['x'],t['y']
    require(t['sha']==digest(canonical([x,y])),'orders')
    arms={}
    logs={}
    for n,tag in ((16,''),(32,'-cold')):
        (v,l),c=measure(fit,x[:n],y[:n])
        logs[str(n)]=dict(l,all=c)
        arms.update({m+tag:z for m,z in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],logs=logs,arms=arms)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('tapes-'+b)
        archive('fit-'+b,lambda g,k:unit(t[g,k]))
