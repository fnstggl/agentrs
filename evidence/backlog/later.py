"""Two paid futures of one uninformative prefix. No inference on hidden identities."""
import sys
from . import port,host
from .records import (FIRST,archive,measure,canonical,digest,require,eligible,read,total)

START=FIRST+2000


def purchase(g,k,base):
    d=host.device(g,k)
    u=host.noise(g)
    def append(x,y,seals,stop,signal):
        while len(x)<stop:
            i=len(x)
            w=[2*(1+(i-16)%13)+1]*12 if signal else port.OPEN[i%2].copy()
            port.order(w,i)
            seals.append(digest(canonical([x,y,w])))
            x.append(w)
            y.append(host.execute(d,w,u[i])[0])
        return dict(x=x,y=y,seals=seals)
    if not base:
        return append([],[],[],16,False)
    return append(base['x'].copy(),base['y'].copy(),base['seals'].copy(),32,
                  base['branch']=='late')


def unit(g,k,branch,base=None):
    if base:
        require(len(base['x'])==16 and base['sha']==digest(canonical([base['x'],base['y']])),
                'shared prefix')
    a,c=measure(purchase,g,k,dict(base,branch=branch) if base else None)
    port.history(a['x'],a['y'])
    cost=total(c,base['cost']) if base else c
    return dict(a,g=g,k=k,sha=digest(canonical([a['x'],a['y']])),cost=cost,
                incremental=c,moves=len(a['x'])*14,additional_moves=224,ok=eligible(cost))


if __name__=='__main__':
    archive('buy-onset',lambda g,k:unit(g,k,'onset'),start=START)
    t=read('buy-onset',START)
    for branch in ('late','neutral'):
        archive('buy-'+branch,lambda g,k:unit(g,k,branch,t[g,k]),start=START)
