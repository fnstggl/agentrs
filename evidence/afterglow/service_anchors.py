"""Reconstruct middle-deadline cold starting states. These are extra audit costs."""
from . import service,walk,search,terminal
from .records import measure,total,digest,canonical,read,archive,FIRST,require
from .fit import package


def recover(h,x,y):
    _,w=search.solve(x,y,20,6600,1)
    v=w['minimum']
    prep=walk.prepare(h,v,x,y)
    q=terminal.choose(h,v,x,y,prep,'joint')['learning'][0]
    return v,w,q


def unit(t,r):
    g,k=t['g'],t['k']
    arms={}
    for n in (20,24):
        x,y=t['x'][:n],t['y'][:n]
        (a,w,q),c=measure(recover,g-FIRST,x,y)
        require(q==r['arms']['fresh'][str(n)]['body']['s'],'cold rerun')
        arms[n]=package(a,w,c,digest(canonical([x,y])))
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    t,r=read('buy-active'),read('service')
    archive('service_anchors',lambda g,k:unit(t[g,k],r[g,k]))
