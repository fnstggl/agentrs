"""Earlier fresh decisions on the committed purchases. All K estimates are right censored at 320."""
import sys
import numpy as np
from lab.condition import execute
from .port import spec, price
from .generate import VARIANTS, models, infer
from .records import FIRST, read, archive, digest, canonical, eligible, require, measure
from .head import fit
from .solve import emit as base, total
from .release import emit, expand
from .grade import score

ORDERS=(0,1,2,4,8,16,32)
MOVES=(0,1,2,4,8,16)


def apply(x,y,source=None):
    if source is None:
        v=base(spec('memoryless',[4]*8,0))
    else:
        (net,h),fee=source
        w,log=infer(net,x,y)
        v=dict(emit(w),model=h,log=log)
    raw=expand(v['raw'])
    head=fit(execute(raw,x),y)['head']
    buf=canonical([raw,head])
    return dict(artifact=v,head=head,wire=len(buf),delivery=digest(buf))


def early(t):
    x,y=t['x'],t['y']
    prior=models(t['g']-FIRST)
    rows={}
    for n in (1,2,4,8):
        a,b=x[:n],y[:n]
        decisions={}
        for name in (VARIANTS if n>1 else ('start',)):
            src=prior[name] if n>1 else None
            r,fee=measure(apply,a,b,src)
            decisions[name]=dict(r,work=fee,cost=total(fee,src[1]) if src else fee)
        rows[str(n)]=dict(prefix=digest(canonical([a,b])),bill=price(n),decisions=decisions)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],rows=rows)


def evaluate(t,pre,end,goal):
    x,y=t['x'],t['y']
    require(t['sha']==pre['sha']==end['sha']==digest(canonical([x,y])),'join')
    zero=1-float(np.abs((goal['a']*32+goal['b']*np.array(goal['z']))/3200-.5).mean())
    early={}
    for p,row in pre['rows'].items():
        n=int(p)
        a,b=x[:n],y[:n]
        require(row['prefix']==digest(canonical([a,b])) and row['bill']==price(n),'order')
        early[p]={}
        for m,d in row['decisions'].items():
            raw=expand(d['artifact']['raw'])
            ok=eligible(d['cost']) and eligible(t['cost'],10)
            q=score(execute(raw,a),execute(raw,goal['x']),b,goal,ok)
            require(d['head']==q['head'] and d['delivery']==digest(canonical([raw,q['head']]))
                    and d['artifact']['sha']==digest(raw.encode()),'display')
            early[p][m]=q
    lines={}
    for m in VARIANTS:
        old=end['arms'][m]
        q=[zero,early['1']['start']['q']]+[early[p][m]['q'] for p in ('2','4','8')]
        q.extend([old['16']['q'],end['arms'][m+'-cold']['32']['q']])
        reached=[n for n,v in zip(ORDERS,q) if v>=.95]
        lines[m]=dict(q=q,primitive=[q[k//10] for k in MOVES],refit32=old['32']['q'],
                     improvement=[v-zero for v in q],capped=10*min(reached or [32]),
                     censored=not reached)
    return dict(early=early,lines=lines)


def judge(*args):
    t=args[0]
    r,c=measure(evaluate,*args)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,**r)


if __name__=='__main__':
    for b in sys.argv[2:]:
        tapes=read('tapes-'+b)
        if sys.argv[1]=='fit':
            archive('early-'+b,lambda g,k:early(tapes[g,k]))
        else:
            require(sys.argv[1]=='score','command')
            args=[tapes,read('early-'+b),read('grade-learn-'+b),read('goals')]
            archive('curve-'+b,lambda g,k:judge(*[a[g,k] for a in args]))
