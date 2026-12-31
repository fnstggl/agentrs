"""Check each purchase before revealing a reply. Rebuild every ordinary candidate."""
import sys
from . import buy,fit,rivals
from .records import FIRST,archive,read,require,measure,digest,canonical


def replay(t,name):
    asked=[]
    def ask(word):
        j=len(asked)
        require(word==t['x'][j],('first divergent order',j))
        asked.append(digest(canonical([t['x'][:j],t['y'][:j],word])))
        return t['y'][j].copy()
    trace=buy.play(ask,name,465510+t['g']-FIRST)
    require(len(asked)==32 and all(t[k]==v for k,v in trace.items()),'buyer')
    if name=='active':
        require(asked==[e['before'] for e in trace['events']],'pre-reply hashes')
    require(t['sha']==digest(canonical([trace['x'],trace['y']])),'response hash')
    return digest(canonical(trace)),asked


def compare(t,name,u,v):
    (seal,steps),c=measure(replay,t,name)
    trials={}
    for z,methods in [(u,fit.METHODS),(v,rivals.RIVALS)]:
        require(t['sha']==z['sha'] and set(z['arms'])==
                {k+tail for k in methods for tail in ('','-cold')},'join')
        for k,a in z['arms'].items():
            n=32 if k.endswith('-cold') else 16
            out,fee=measure(fit.release,t['x'][:n],t['y'][:n],k.removesuffix('-cold'))
            require(canonical(dict(out,cost=a['cost']))==canonical(a),
                    ('rebuild',t['g'],t['k'],k))
            trials[k]=dict(cost=fee,release=digest(canonical(out)))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],decisions=seal,steps=steps,buyer=c,
                arms=trials,additional_moves=0)


if __name__=='__main__':
    for name in sys.argv[1:]:
        t,u,v=[read(label+'-'+name) for label in ('buy','fit','rivals')]
        archive('check-'+name,lambda g,k:compare(t[g,k],name,u[g,k],v[g,k]))
