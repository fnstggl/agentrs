"""Cold sign and center calibration on the actual programs in a separate process."""
import sys
import numpy as np
from lab.condition import execute
from .solve import emit
from .port import history,price
from .records import archive,measure,require,eligible,digest,canonical,read
from .buyer import BUYERS
from .head import fit,apply


def seal(z):
    return digest(z.astype(np.int8).tobytes())


def score(train,test,y,goal,ok):
    f=fit(train,y)
    target=np.asarray(goal['z'])
    true=(goal['a']*32+goal['b']*target)/3200
    p=apply(f['head'],test)
    err=np.abs(true-p)
    require(err.shape==(128,24),'measure')
    calibration=np.abs(true-apply(f['head'],target))
    oracle=(goal['a']*32+goal['b']*test)/3200
    return dict(ok=ok,q=1-float(err.mean()) if ok else 0,mse=float((err**2).mean()),
        front=float(err[:,:8].mean()),tail=float(err[:,8:].mean()),
        probability_matches=int((p==true).sum()),exact=int((test==target).sum()),
        true_head_q=1-float(np.abs(true-oracle).mean()),true_state_q=1-float(calibration.mean()),
        train=seal(train),test=seal(test),prediction=digest(p.tobytes()),**f)


def privileged(g,k):
    from .host import install
    env=install(g,k)
    mode='flux' if env['change'] else 'current' if env['rho'] else 'memoryless'
    return dict(mode=mode,r=env['rho'],gains=env['gains'][:8])


def grade(t,f,goal,oracle=False):
    x,y=t['x'],t['y']
    history(x,y,32)
    i=t['g'],t['k']
    require(i==(f['g'],f['k'])==(goal['g'],goal['k']) and
            t['sha']==f['sha']==digest(canonical([x,y])),'membership')
    require(t['prices']=={str(n):price(n) for n in (16,32)},'price')
    for n in (16,32):
        require(f['logs'][str(n)]['prefix']==digest(canonical([x[:n],y[:n]])),'prefix')
    entries=f['arms'].copy()
    if oracle:
        v,bill=measure(emit,privileged(*i))
        entries['oracle']=dict(v,cost=bill)
    def run(raw):
        return execute(raw,x),execute(raw,goal['x'])
    cache={}
    arms={}
    for m,row in entries.items():
        h=digest(row['raw'].encode())
        require(h==row['sha'],'release')
        if h not in cache:
            cache[h]=measure(run,row['raw'])
        (train,test),_=cache[h]
        ok=eligible(row['cost']) and eligible(t['cost'],10)
        arms[m]={}
        for n in ([32] if m.endswith('-cold') else [16,32]):
            q,fee=measure(score,train[:n],test,y[:n],goal,ok)
            if m=='oracle':
                require(q['exact']==3072 and q['true_head_q']==1,'solution')
            arms[m][str(n)]=dict(q,cost=fee,artifact=h)
    return dict(g=i[0],k=i[1],sha=t['sha'],arms=arms,execution={h:c for h,(_,c) in cache.items()},
                reference=entries['oracle'] if oracle else None)


if __name__=='__main__':
    stage=sys.argv[1]
    goals=read('goals')
    for b in sys.argv[2:] or BUYERS:
        t,f=read('tapes-'+b),read(stage+'-'+b)
        archive('grade-'+stage+'-'+b,lambda g,k:grade(t[g,k],f[g,k],goals[g,k],stage=='fit'))
