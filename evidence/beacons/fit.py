"""Same-tape induction. Charge the full cold prior to every consumer."""
import sys
import numpy as np
from .port import history
from .compile import emit
from .records import digest,canonical,read,archive,require,measure,total
from . import belief as b

BASE=('old','keys','neutral','library','random','peak','pool','local','reverse')
CHALLENGE=('rival','identity')


def seen(k):
    return 1-np.mean((1-k/10)**np.arange(24))


S,A,C=seen(1),seen(2),seen(3)/3
B=2*S-A
INCIDENCE=np.eye(10)[b.PAIRS].sum(1)
COV=C*(INCIDENCE@INCIDENCE.T)+(A-2*C)*np.eye(45)


def neutral():
    return [-1,[[(j+1)%10,(j+2)%10,0] for j in range(10)]]


def local(table,p):
    # Mean improvement (four times the score gain) for each local route
    # relative to the zero direction, before the shared head is refitted.
    mass=b.marginal(table,p)
    centered=mass[:,0]-mass[:,1]
    z=np.hstack((centered[0]@COV,centered[1]*B,centered[0]@INCIDENCE*A/2))
    gain=2*np.abs(z)-np.repeat([A,B,S],[45,45,10])
    spec=neutral()
    trace=[]
    for j,v in enumerate(gain):
        allowed=np.r_[np.tile(INCIDENCE[:,j]==0,2),np.arange(10)!=j]
        i=int(np.where(allowed,v,-np.inf).argmax())
        code=(i//45+1)*(1 if z[j,i]>=0 else -1)
        if i>=90:
            a=i-90
            row=[a,min(set(range(10))-{a,j}),code]
        else:
            row=[*b.PAIRS[i%45].tolist(),code]
        trace.append([row,float(v[i])])
        if v[i]>0:
            spec[1][j]=row
    ctrl=b.top(table,p,'pool')
    if not ctrl[1]:
        spec=ctrl
    return spec,dict(marginals=mass.tolist(),actions=trace)


def key(x,y):
    a=np.asarray(x)
    q=(a%2*2-1)*y
    dot=q.sum()
    d=[abs(dot)]+[abs(dot-2*q[a//2==j].sum()) for j in range(10)]
    return [(int(np.argmax(d))-1)%11,[]],dict(dots=list(map(int,d)))


def catalog(stats,seed):
    t=b.subset(seed)
    p=b.posterior(t,stats)
    return dict(emit(b.top(t,p,'pool')),work=dict(b.evidence(t,p),seed=seed))


def pooled(m,t,p,summary):
    s,log=local(t,p) if m=='local' else (b.top(t,p,m),{})
    return dict(emit(s),work=dict(summary,**log))


def fit(x,y,method='base'):
    history(x,y)
    options={}
    def put(m,z,c):
        options[m]=dict(z,cost=c,prefix=digest(canonical([x,y])))
    if method=='challenge':
        from .review.rival import solve
        for m in CHALLENGE:
            (s,log),w=measure(solve,x,y)
            v,c=measure(emit,s)
            put(m,dict(v,work=log),total(w,c))
        require(all(v==options['identity'][k] for k,v in options['rival'].items() if k!='cost'),
                'solver replay')
        return options
    for m,arg in [('old',[10,[]]),('neutral',neutral())]:
        v,c=measure(emit,arg)
        put(m,dict(v,work={}),c)
    (s,log),w=measure(key,x,y)
    v,c=measure(emit,s)
    put('keys',dict(v,work=log),total(c,w))
    counts,w=measure(b.statistics,x,y)
    for m,seed in [('library',74981),('random',100301+len(x))]:
        v,c=measure(catalog,counts,seed)
        put(m,v,total(c,w))
    b.rings.cache_clear()
    t,setup=measure(b.rings)
    p,fee=measure(b.posterior,t,counts)
    summary,summary_fee=measure(b.evidence,t,p)
    for m in ('pool','peak','local'):
        v,c=measure(pooled,m,t,p,summary)
        put(m,v,total(c,fee,w,setup,summary_fee))
    def reorder():
        alt=b.statistics(x[::-1],y[::-1])
        q=b.posterior(t,alt)
        return pooled('pool',t,q,b.evidence(t,q))
    v,c=measure(reorder)
    require(v['raw']==options['pool']['raw'] and v['work']==summary,'order')
    put('reverse',v,total(c,setup))
    return options


def unit(t,stage):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        v=fit(t['x'][:n],t['y'][:n],stage)
        arms.update({m+suffix:z for m,z in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    stage=sys.argv[1]
    require(stage in ('base','challenge'),'stage')
    for name in sys.argv[2:]:
        t=read('buy-'+name)
        archive(stage+'-'+name,lambda g,k:unit(t[g,k],stage))
