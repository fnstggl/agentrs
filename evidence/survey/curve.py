"""Price the first complete reply separately from active path orders."""
import sys
import numpy as np
from lab.traverse import execute
from .reason import locked,fit,LEVELS,encode,combine
from .records import FIRST,read,archive,digest,canonical,measure,require,eligible
from .rebind import LIFT
from .grade import grade_one
from .port import history,prices


def build(t):
    g,k=t['g'],t['k']
    x,y=t['x'],t['y']
    history(x,y,32)
    models,costs=locked(g-FIRST)
    arms={}
    for n in (1,2,4,8):
        (specs,notes),charge=measure(fit,x[:n],y[:n],models,costs)
        reports={}
        for m in LEVELS:
            (spec,fee)=specs[m]
            v,c=measure(encode,spec)
            reports[m]=dict(sha=v['sha'],raw=v['raw'].replace(LIFT,'@move@'),
                            cost=combine([fee,c]),sign_only=n<3)
        arms[str(n)]=dict(prefix=digest(canonical([x[:n],y[:n]])),reports=reports,
                         log=notes,prices=prices(n),fit=charge)
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


def grade(t,v,goal,ref,service):
    x,y=t['x'],t['y']
    require(t['sha']==v['sha']==ref['sha']==service['sha']==digest(canonical([x,y])),'source')
    target=np.array(goal['y'])
    zero=int(np.sum(target==1))
    out={}
    for m in LEVELS:
        arms={'0':dict(hits=zero,q=zero/3072,ok=True,head=1)}
        for n in (1,2,4,8):
            d=v['arms'][str(n)]
            require(d['prefix']==digest(canonical([x[:n],y[:n]])),'prefix')
            r=d['reports'][m]
            raw=r['raw'].replace('@move@',LIFT)
            require(digest(raw.encode())==r['sha'],'artifact')
            train=execute(raw,x[:n])
            pred=execute(raw,goal['x'])
            ok=eligible(t['cost'],10) and eligible(r['cost'])
            q=grade_one(train,pred,y[:n],target,ok)
            if m=='live' and n in (4,8):
                require(q['prediction']==service['scores']['repeat']['fresh'][str(n)]['prediction'],'service')
            arms[str(n)]=q
        for n,tag in [(16,''),(32,'-cold')]:
            arms[str(n)]=ref['arms'][m+tag][str(n)]
        require(arms['1']['hits']==arms['2']['hits'],'commissioning')
        cap=next((int(p) for p,r in arms.items() if r['q']>=.95),None)
        out[m]=dict(orders=arms,first=cap,capped=15*(32 if cap is None else cap),
            delta={p:z['hits']-zero for p,z in arms.items()},
            moves={str(i):arms[str(i//15)]['hits'] for i in (0,1,2,4,8,16)})
    return out


def inspect(*args):
    result,c=measure(grade,*args)
    t=args[0]
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=result,grade=c)


if __name__=='__main__':
    for b in sys.argv[2:]:
        tapes=read('tapes-'+b)
        if sys.argv[1]=='fit':
            archive('curve-'+b,lambda g,k:build(tapes[g,k]))
        else:
            require(sys.argv[1]=='grade','mode')
            a=[tapes,read('curve-'+b),read('goals'),read('grade-learn-'+b),read('service-grade-'+b)]
            archive('curve-grade-'+b,lambda g,k:inspect(*[z[g,k] for z in a]))
            for k in ('Lag','Run'):
                for m in LEVELS:
                    z=[t['arms'][m] for (_,h),t in read('curve-grade-'+b).items() if k==h]
                    print(b,k,m,[sum(t['orders'][str(n)]['hits'] for t in z) for n in (0,1,2,4,8,16,32)],
                          sum(t['first'] is not None for t in z),sum(t['capped'] for t in z))
