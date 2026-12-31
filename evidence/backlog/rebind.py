"""Change generated constants alone. Release the same public choice of denial writes."""
import sys
import numpy as np
from . import binding as b,learned,retune
from .compile import emit
from .records import archive,read,measure,require,digest,canonical,FIRST,total

MODES={'live':(0,100),'identity':(0,100),'initial':(0,0),'n100':(0,1),
        'n1000':(0,10),'repeated':(1,100),'exchange':(2,100),'median':(0,-1)}


def values(a,group,mode,receipts):
    i,n=MODES[mode]
    if n<0:
        return b.middle(a),None
    w=retune.load(group,n)[i,0]
    seal=digest(w.tobytes())
    if n:
        require(receipts[n-1]['updates'][b.MODES[i]]['seal']==seal,'frozen binder')
    result=b.forward(w,a)[0]
    if not n:
        require(np.array_equal(result,b.average(a)),'initial')
    return result,seal


def generate(x,y,group,seals,mode,receipts):
    s,log,bank=learned.choose(x,y,'live',group,seals)
    a=b.evidence([x],[y],bank[None,...],3)[0]
    v,seal=values(a,group,mode,receipts)
    weights=b.rounded(v)
    if not log['bypass']:
        s[1]=weights[log['index']].tolist()
    detail=dict(learned=log,features=digest(a.tobytes()),weights=weights.tolist(),
                prior=seal,continuous=digest(v.tobytes()))
    return s,detail


def unit(t,initial,logs,reports):
    group=t['g']-FIRST
    require(t['sha']==initial['sha']==digest(canonical([t['x'],t['y']])),'history')
    seals=learned.snapshot(logs)
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        original=initial['arms']['live'+suffix]
        for mode in MODES:
            (s,log),c=measure(generate,x,y,group,seals,mode,reports)
            require(log['learned']==original['work'] and s[2:]==original['spec'][2:]
                    and s[0]==original['spec'][0],'hold routing')
            compiled,w=measure(emit,s)
            arms[mode+suffix]=dict(compiled,work=log,cost=total(c,w),
                                   prefix=digest(canonical([x,y])))
        a,r=arms['live'+suffix],arms['identity'+suffix]
        require(all(v==r[k] for k,v in a.items() if k!='cost'),'binder replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    histories=learned.histories()
    reports=retune.reports()
    for name in sys.argv[1:]:
        t=read('buy-'+name)
        v=read('learned-'+name)
        archive('rebind-'+name,lambda g,k:unit(t[g,k],v[g,k],histories[g-FIRST],reports[g-FIRST]))
