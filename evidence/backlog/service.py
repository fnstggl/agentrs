"""Measured prefix calls with local lifetime for all retained objects."""
import sys
from . import mix,reweight,grade
from .compile import emit
from .increment import Fit
from .records import (FIRST,read,archive,digest,canonical,require,total,measure,eligible)

TIMES=(1,4,8,16,24,32)
METHODS=('live','cache','scratch','integral','paired','increment')


def answer(method,group,reports,x,y,state):
    if method=='increment':
        if state is None:
            state=Fit()
        out=state.feed(x,y)
        keep=state.dump()
    else:
        direct=method in ('paired','integral')
        w=None if direct else state
        if method=='cache':
            state={} if state is None else state
            if 'prior' not in state:
                state['prior']=mix.prior(group,'live',reports)
            w=state['prior']
        elif not direct and state is None:
            w=mix.prior(group,'live' if method in ('live','scratch') else method,reports)
            if method=='live':
                state=w
        s,detail=mix.decide(x,y,method if direct else 'live',w)
        out=emit(s)
        keep=b'' if state is None else w.tobytes()
    h=grade.refit(out['raw'],x,y)
    blob=canonical([x,y])
    out.update(head=h,prefix=digest(blob),retained=len(keep),transcript=len(blob),
               memory=digest(keep))
    out['serialized']=len(canonical(out))
    return out,state


def pathwork(t,method,deadlines,reports):
    costs=[]
    steps={}
    state=None
    for n in deadlines:
        (z,state),c=measure(answer,method,t['g']-FIRST,reports,t['x'][:n],t['y'][:n],state)
        costs.append(c)
        spent=total(*costs)
        steps[n]=dict(z,cost=c,cumulative=spent,ok=t['ok'] and eligible(spent))
    return steps


def unit(t,reference,reports):
    pos=(t['g']-FIRST)%len(METHODS)
    rotation=METHODS[pos:]+METHODS[:pos]
    require(t['sha']==reference['sha']==digest(canonical([t['x'],t['y']])),'tape')
    work={}
    for mode in ('all','final'):
        arms={}
        for m in rotation:
            arms[m]=pathwork(t,m,TIMES if mode=='all' else (32,),reports)
        for n,v in arms['live'].items():
            for m in ('cache','scratch'):
                require(all(v[key]==arms[m][n][key] for key in ('raw','prefix','head')),'parity')
            if n in (16,32):
                for key in ('live','integral','paired'):
                    require(arms[key][n]['raw']==reference['arms'][key+('-cold' if n==32 else '')]['raw'],
                            'original fit')
        work[mode]=arms
    for m in METHODS:
        require(work['final'][m][32]['sha']==work['all'][m][32]['sha'],'sufficient statistics')
    early={m:pathwork(t,m,(1,),reports) for m in ('initial','n100','n1000')}
    return dict(g=t['g'],k=t['k'],sha=t['sha'],rotation=rotation,buyer=t['cost'],
                early=early,start=dict(emit([0,[],[],[]]),head=1,ok=True),work=work)


if __name__=='__main__':
    hs=reweight.reports()
    for name in sys.argv[1:]:
        tapes=read('buy-'+name)
        ref=read('mix-'+name)
        archive('service-'+name,lambda g,k:unit(tapes[g,k],ref[g,k],hs[g-FIRST]))
