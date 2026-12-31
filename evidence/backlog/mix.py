"""Final reversal-policy revision. Common loads, graph syntax and ordered purchases."""
import sys
import numpy as np
from . import learned,port,infer,mass,reweight
from .compile import emit
from .records import require,total,measure,digest,canonical,read,archive,FIRST

TRAINED={'live':(0,100),'identity':(0,100),'initial':(0,0),'n100':(0,1),
         'n1000':(0,10),'repeated':(1,100),'scramble':(2,100),'blind':(3,100),
         'guard':(0,100)}
METHODS=(*TRAINED,'integral','paired','draw')


def prior(group,method,reports):
    i,n=TRAINED[method]
    v=reweight.load(group,n)[i,0]
    if n:
        require(reports[n-1]['updates'][mass.MODES[i]]['seal']==digest(v.tobytes()),'prior')
    return v


def rank(bank,extra,n,method,w=None):
    e=extra[:,0]*10
    if method in TRAINED:
        q=mass.forward(w,mass.input_rows(bank,extra,method=='blind'))[0]
    elif method=='integral':
        q=e
    elif method=='paired':
        q=np.full(len(e),-1.e6)
        for j in (learned.HOLD,learned.UNDO):
            q[j]=e[j]
    elif method=='draw':
        q=np.random.default_rng([129074,n]).random(len(e))
    else:
        raise ValueError('ranker')
    return int(q.argmax()),q


def decide(x,y,method,w):
    port.history(x,y)
    bs,loads,es=mass.calculate([x],[y],3)
    bank,weights,extra=bs[0],loads[0],es[0]
    index,q=rank(bank,extra,len(x),method,w)
    control,best=infer.control(np.asarray(x),np.asarray(y))
    baseline=best/np.size(x)+np.log(2)
    score=extra[:,0].max()*10/np.size(x) if method=='guard' else bank[:,14].max()
    bypass=bool(baseline>score)
    picked=control if bypass else learned.spec(weights[index],index)
    log=dict(index=index,scores=q.tolist(),integral=(10*extra[:,0]).tolist(),
             bank=digest(bank.tobytes()),extra=digest(extra.tobytes()),
             prior=None if w is None else digest(w.tobytes()),
             control=control[0],baseline=float(baseline),bypass=bypass,
             weights=digest(weights.astype('<i4').tobytes()))
    return picked,log


def solve(x,y,group,reports,method):
    w=prior(group,method,reports) if method in TRAINED else None
    s,log=decide(x,y,method,w)
    return dict(emit(s),work=log,prefix=digest(canonical([x,y])))


def unit(t,b,receipts):
    require(t['sha']==b['sha']==digest(canonical([t['x'],t['y']])),'paid')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        previous=b['arms']['initial'+suffix]['work']
        for m in METHODS:
            a,c=measure(solve,x,y,t['g']-FIRST,receipts,m)
            work=a['work']
            require(work['weights']==digest(np.array(previous['weights'],dtype='<i4').tobytes())
                    and work['bank']==previous['learned']['bank'],'proposal parity')
            if m!='guard':
                require(work['bypass']==previous['learned']['bypass'],'unchanged admission')
            arms[m+suffix]=dict(a,cost=c)
        one,two=arms['live'+suffix],arms['identity'+suffix]
        require(all(v==two[k] for k,v in one.items() if k!='cost'),'replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    receipts=reweight.reports()
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        b=read('rebind-'+name)
        archive('mix-'+name,lambda g,k:unit(t[g,k],b[g,k],receipts[g-FIRST]))
