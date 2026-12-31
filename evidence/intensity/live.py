"""One conditional inverse for the locked data and its fresh reconstructions."""
import sys
import numpy as np
from . import editor,port
from .records import archive,read,measure,total,digest,canonical,require
from .train import frozen,signature
from .compile import emit
from .solve import unit

CHECKS={'live':(1000,'true'),'initial':(0,'true'),'short':(100,'true'),
        'shift':(1000,'shift'),'repeat':(1000,'repeat')}
SCALE={'long':(10000,'true'),'long-repeat':(10000,'repeat'),'long-shift':(10000,'shift')}


def install(g,which):
    return {m:frozen(g,n)[kind] for m,(n,kind) in which.items()}


def search(x,y,param,m):
    if m=='pool-learn':
        return editor.breadth(x,y,param)
    if m=='restart':
        return editor.solve(x,y,param,start=port.BASE,order=(1,0)*3)
    if m=='library':
        return editor.library(x,y)
    if m in ('loss','random'):
        return editor.solve(x,y,None,m)
    return editor.solve(x,y,param)


def produce(x,y,weights,roster):
    out,log={},{}
    for m in roster:
        w=weights.get(m,weights.get('live'))
        if m in ('loss','library','random'):
            w=None
        (sp,l),fee=measure(search,x,y,w,m)
        interventions=[(m,None)]
        if m=='live':
            interventions.extend([('cut','cut'),('sham','sham'),('restore',None)])
        for tag,edit in interventions:
            obj,c=measure(emit,sp,edit)
            out[tag]=dict(obj,edit=edit,fit=fee,compile=c,cost=total(fee,c))
        log[m]=dict(l,prior=signature(*w) if w is not None else None)
    return out,log


def release(t,scale=False):
    check=SCALE if scale else CHECKS
    w,setup=measure(install,t['g'],check)
    roster=list(check)+([] if scale else ['pool-learn','restart','loss','random','library'])
    z=unit(t,lambda x,y:produce(x,y,w,roster))
    # Charge loading the whole bundle to each standalone arm.
    for u in z['arms'].values():
        u['cost']=total(u['cost'],setup)
    return dict(z,setup=setup)


def replay(t,prior):
    w=frozen(t['g'],1000)['true']
    def reconstruct():
        log={}
        for n in (16,32):
            x,y=t['x'][:n],t['y'][:n]
            q,l=search(x,y,w,'live')
            u=prior['logs'][str(n)]
            require(u['prefix']==digest(canonical([x,y])),'ordered prefix')
            require(canonical(dict(l,prior=signature(*w)))==canonical(u['live']),'trajectory')
            z=emit(q)
            p=prior['arms']['live'+('-cold' if n==32 else '')]
            require(all(z[k]==p[k] for k in z),'replay bytes')
            log[n]=dict(trajectory=digest(canonical(l)),sha=z['sha'])
        return log
    z,c=measure(reconstruct)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],log=z,cost=c,actions=0)


def run(stage,b):
    t=read('buy-'+b)
    if stage=='replay':
        src=read('learn-'+b)
        archive('replay-'+b,lambda g,k:replay(t[g,k],src[g,k]))
        return
    require(stage in ('learn','scale'),'stage')
    archive(stage+'-'+b,lambda g,k:release(t[g,k],stage=='scale'))


if __name__=='__main__':
    for name in sys.argv[2:]:
        run(sys.argv[1],name)
