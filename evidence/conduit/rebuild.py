"""Replay on archives alone. Assert each next order before revealing any bits."""
import sys
from . import buy,fit,pool
from .records import canonical,digest,require,read,archive,measure


def replay(t):
    asked=[]
    def ask(word):
        j=len(asked)
        require(word==t['x'][j],('first divergent order',j))
        asked.append(digest(canonical([word,t['y'][:j]])))
        return t['y'][j].copy()
    if 'events' in t:
        from .review.design import design
        trace=design(ask)
        require(trace['events']==t['events'],'buyer decisions')
    else:
        trace=buy.blind(ask,'uniform' if t['x'][2]!=buy.classify() else 'density',t['seed'])
    require(len(asked)==32 and t['work']==trace['work'] and
            t['sha']==digest(canonical([trace['x'],trace['y']])),'buyer')
    return digest(canonical(trace)),asked


def compare(t,u,v):
    (seal,steps),c=measure(replay,t)
    trials={}
    for unit,z in ((fit.release,u),(pool.release,v)):
        require(t['sha']==z['sha'],'join')
        for k,a in z['arms'].items():
            n=32 if k.endswith('-cold') else 16
            out,fee=measure(unit,t['x'][:n],t['y'][:n],k.removesuffix('-cold'))
            require(dict(out,cost=a['cost'])==a,('rebuild',t['g'],t['k'],k))
            trials[k]=dict(cost=fee,release=digest(canonical(out)))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],decisions=seal,steps=steps,buyer=c,arms=trials,
                additional_moves=0)


if __name__=='__main__':
    for name in sys.argv[1:]:
        t,u,v=[read(label+'-'+name) for label in ('buy','fit','pool')]
        archive('check-'+name,lambda g,k:compare(t[g,k],u[g,k],v[g,k]))
