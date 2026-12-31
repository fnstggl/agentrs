"""Re-execute every acquisition and the initial learned editor from reset."""
import sys
from .records import FIRST,measure,require,digest,canonical,read,archive
from . import buy,guide


def acquisition(t,name):
    asked=[]
    def ask(word):
        j=len(asked)
        require(word==t['x'][j],('order',j))
        asked.append(digest(canonical([t['x'][:j],t['y'][:j],word])))
        return t['y'][j].copy()
    out=buy.play(ask,name,239914+t['g']-FIRST)
    require(len(asked)==32 and all(t[k]==v for k,v in out.items()),'buyer')
    require(asked==[v['before'] for v in out['events']],'history')
    return digest(canonical(out))


def run(name):
    data=read('buy-'+name)
    tasks=read('learn-'+name) if name in ('plain','active') else {}
    cache={}
    def unit(g,k):
        t=data[g,k]
        signature,cost=measure(acquisition,t,name)
        checks={}
        if tasks:
            if g not in cache:
                cache[g]=guide.priors(g-FIRST)['true',10000][0]
            a=tasks[g,k]
            for m,n,u,v in [('live',16,6,2048),('live-cold',32,6,2048),('live-long-cold',32,8,6144)]:
                z,c=measure(guide.release,t['x'][:n],t['y'][:n],cache[g],'true',u,v)
                old=a['arms'][m]
                require(dict(z,cost=old['cost'])==old,'initial releases')
                if n==16:
                    require(z['raw']==a['arms']['identity']['raw']==a['arms']['restore']['raw'],'identity')
                checks[m]=dict(sha=z['sha'],seal=digest(canonical(z)),cost=c)
        return dict(g=g,k=k,sha=t['sha'],trace=signature,buyer=cost,additional_moves=0,checks=checks)
    archive('check-'+name,unit)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
