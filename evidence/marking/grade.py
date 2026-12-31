"""Execute only delivered D01 artifacts. Charge each required readout and preserve cold competitors."""
import sys
import numpy as np
from lab.integer_batch import run
from .logic import choose,expression,restore,fit
from .records import read,archive,require,digest,canonical,measure,total,eligible
from .port import price,check


def quality(pred,y):
    a,b=np.asarray(pred,dtype=bool),np.asarray(y,dtype=bool)
    require(a.shape==b.shape==(128,24),'goal')
    return dict(uniform=int((a[:64]!=b[:64]).sum()),persistent=int((a[64:]!=b[64:]).sum()),
                fp=int((a&~b).sum()),fn=int((b&~a).sum()),equal=int((a==b).sum()),
                prediction=digest(a.tobytes()))


def evaluate(t,arms,goals):
    x,y=t['x'],t['y']
    check(x,y)
    require(t['prices']=={str(n):price(n) for n in (16,32)} and
            t['sha']==digest(canonical([x,y])) and
            (t['g'],t['k'])==(goals['g'],goals['k']),'join')
    scores={}
    cache={}
    for m,d in arms.items():
        h=d['sha']
        vm=restore(d)
        if h not in cache:
            cache[h]=measure(run,vm,goals['x'])
        test,judge=cache[h]
        scores[m]={}
        for n in ((32,) if m.endswith('-cold') else (16,32)):
            w,fee=measure(fit,d,x[:n],y[:n])
            if n==16 or m.endswith('-cold'):
                require(w==d['head'],'fit')
                costs=d['cost']
            else:
                costs=total(d['cost'],fee)
            ok=eligible(t['cost'],10) and eligible(costs)
            r=quality(test^w['flip'],goals['y'])
            q=r['equal']/3072 if ok else 0
            scores[m][str(n)]=dict(r,head=w,artifact=h,q=q,ok=ok,charge=costs,
                                    test=judge,readout=fee)
    return scores


def reference(g,k):
    from .host import install
    ids,_=install(g,k)
    if k in ('Keep','Invert','Rewire'):
        return ids[-1] if k=='Rewire' else 0
    return expression([int(k=='Concurrent'),*ids])


def unit(t,f,goal,active):
    require(t['sha']==f['sha'] and (t['g'],t['k'])==(f['g'],f['k']),'fit')
    x,y=t['x'],t['y']
    for n in (16,32):
        require(f['logs'][str(n)]['prefix']==digest(canonical([x[:n],y[:n]])),'prefix')
    v,c=measure(choose,reference(t['g'],t['k']),x[:16],y[:16])
    extra=dict(oracle=dict(v,cost=c))
    if active:
        from .adaptive import decode
        v,c=measure(decode,x,y)
        extra['constructed-cold']=dict(v,cost=c)
    arms,cost=measure(evaluate,t,{**f['arms'],**extra},goal)
    require(all(m['equal']==3072 for m in arms['oracle'].values()),'oracle')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],extras=extra,arms=arms,cost=cost)


if __name__=='__main__':
    goals=read('goals')
    for b in sys.argv[1:]:
        t,f=read('tapes-'+b),read('fit-'+b)
        archive('grade-'+b,lambda g,k:unit(t[g,k],f[g,k],goals[g,k],b=='adaptive'))
