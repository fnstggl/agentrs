"""Late revelation after 24 orders. Results stay separate from durability."""
import numpy as np
from .secondary import LATE
from .records import FIRST,read,archive,measure,total,digest,canonical,require
from .train import frozen
from .solve import release
from .editor import solve
from .inverse import conventional
from .refine import solve_both


def unit(t,other):
    g,k=t['g'],t['k']
    x,y=t['x'],t['y']
    w,load=measure(frozen,g-LATE+FIRST,1000)
    (initial,trace),c=measure(solve,x[:16],y[:16],w['true'])
    arms=dict(frozen=release(initial,total(c,load)))
    logs=dict(frozen=dict(trace=trace,price=16,observed=16,fit=c))
    init=arms['frozen']
    play24=lambda a:a[:24]+a[16:24]
    play16=lambda a:a[:16]*2
    probes=dict(update=(x,y,initial,32),fresh=(x,y,None,32),
        earlier=(x[:24],y[:24],initial,24),last_old=(play24(x),play24(y),initial,24),
        withheld=(x[:16],y[:16],initial,16),old=(play16(x),play16(y),initial,16),
        swap=(x,y[:24]+other['y'][24:],initial,24),restore=(x,y,initial,32))
    for m,(a,b,start,n) in probes.items():
        (sp,l),cost=measure(solve,a,b,w['true'],'learn',None,start)
        require(l['read']==digest(canonical([a,b])),'observed prefix')
        fee=total(load,cost) if start is None else total(init['cost'],cost)
        arms[m]=release(sp,fee)
        logs[m]=dict(trace=l,price=32,observed=n,fit=cost,
                     checkpoint=None if start is None else init['sha'])
    require(arms['update']['raw']==arms['restore']['raw'] and
            logs['update']['trace']==logs['restore']['trace'],'restore')
    v,bill=measure(solve_both,x,y)
    arms['refined']=release(v['peak'],bill)
    arms['consensus']=release(v['distilled'],bill)
    logs['discrete']=v['work']
    pool,cost=measure(conventional,x,y)
    arms['family']=release(pool['best'],cost)
    logs['family']=pool
    return dict(g=g,k=k,sha=t['sha'],load=load,swap_source=other['g'],arms=arms,logs=logs)


def run():
    t=read('buy-delay',LATE)
    def single(g,k):
        other=t[LATE+(g+1-LATE)%8,k]
        if k in ('Window','Motion'):
            for a in ('x','y'):
                require(t[g,'Window'][a][:24]==t[g,'Motion'][a][:24],'identical opening')
        z,c=measure(unit,t[g,k],other)
        return dict(z,cost=c)
    archive('delay',single,start=LATE)


if __name__=='__main__':
    run()
