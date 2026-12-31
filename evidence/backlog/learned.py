"""The deployment policy gets only the paid prefix and one independent practice prior."""
import sys
import numpy as np
from . import learn,proposals,train,infer
from .records import (archive,read,measure,total,require,digest,canonical,FIRST)
from .compile import emit
from .port import history

PRACTICE={'live':(100,0),'identity':(100,0),'initial':(0,0),'n100':(1,0),
          'n1000':(10,0),'repeated':(100,1),'scramble':(100,2),'blind':(100,3)}
METHODS=(*PRACTICE,'draw','in_sample','halves','hold','paired')
DENIALS=proposals.rules(3)
HOLD=DENIALS.index((2,3,4))
UNDO=DENIALS.index((3,4,0))


def prior(group,method,seals):
    n,i=PRACTICE[method]
    w=train.load(group,n)[i,0].copy()
    require(digest(w.tobytes())==seals[n,i],'frozen scorer')
    return w


def snapshot(logs):
    return {(n,i):logs[max(0,n-1)]['report'][m]['after' if n else 'before']
            for n,i in PRACTICE.values() for m in (learn.MODES[i],)}


def spec(row,k):
    return [-1,row[:14].astype(int).tolist(),[list(DENIALS[k]),[1,2,3]],[2,1,1]]


def select(bank,method,theta,orders):
    z=bank[:,14:32]
    if method in PRACTICE:
        score=learn.predict(theta,z,method=='blind')
    elif method=='draw':
        score=np.random.default_rng([129074,orders]).random(len(z))
    elif method in ('in_sample','halves'):
        score=z[:,int(method=='halves')]
    elif method in ('hold','paired'):
        score=np.full(len(z),-10.)
        score[HOLD]=z[HOLD,0]
        if method=='paired':
            score[UNDO]=z[UNDO,0]
    else:
        raise ValueError('method')
    return int(score.argmax()),score.tolist()


def choose(x,y,method,group,seals):
    history(x,y)
    bank=proposals.offer([x],[y],3)[0]
    theta=prior(group,method,seals) if method in PRACTICE else None
    k,scores=select(bank,method,theta,len(x))
    control,base=infer.control(np.asarray(x),np.asarray(y))
    baseline=base/np.size(x)+np.log(2)
    bypass=bool(baseline>bank[:,14].max())
    log=dict(bank=digest(bank.tobytes()),scores=scores,index=k,control=control[0],
             baseline=float(baseline),bypass=bypass,
             prior=None if theta is None else digest(theta.tobytes()))
    return (control if bypass else spec(bank[k],k)),log,bank


def unit(t,logs):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    group=t['g']-FIRST
    seals=snapshot(logs)
    arms={}
    proposals_at={}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],t['y'][:n]
        prefix=digest(canonical([x,y]))
        for m in METHODS:
            (s,log,bank),work=measure(choose,x,y,m,group,seals)
            z,c=measure(emit,s)
            if m=='live':
                proposals_at[n]=bank.tolist()
            else:
                require(proposals_at[n]==bank.tolist(),'bank parity')
            arms[m+suffix]=dict(z,cost=total(work,c),work=log,prefix=prefix)
        a,b=arms['live'+suffix],arms['identity'+suffix]
        require(all(v==b[k] for k,v in a.items() if k!='cost'),'learner replay')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,banks=proposals_at)


def histories():
    import gzip,json
    from .records import path
    data=json.loads(gzip.decompress(path('practice').read_bytes()))
    require([r['history'] for r in data]==list(range(8)),'practice')
    return [r['logs'] for r in data]


if __name__=='__main__':
    logs=histories()
    for name in sys.argv[1:]:
        tapes=read('buy-'+name)
        archive('learned-'+name,lambda g,k:unit(tapes[g,k],logs[g-FIRST]))
