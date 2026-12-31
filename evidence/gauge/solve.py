"""Conventional release. No goals, installation or generator key are inputs to the fit."""
import sys
import numpy as np
from lab.condition import build
from .port import spec,history,GAINS,MODES
from .records import measure,require,canonical,digest,archive,read
from .pool import solve
from .buyer import BUYERS

POOL=('memoryless','best','modal','marginal')


def total(*costs):
    return dict(cpu=sum(r['cpu'] for r in costs),wall=sum(r['wall'] for r in costs),
                kib=max(r['kib'] for r in costs))


def emit(v):
    vm=build(**v)
    raw=vm.dump()
    return dict(spec=v,raw=raw,sha=digest(raw.encode()),nodes=len(vm.ops),cells=len(vm.initial),
        units=len(vm.ops)+sum(len(z[2]) for z in vm.ops if z[0]=='gather'))


def randomize(n):
    rng=np.random.default_rng(31240+n)
    mode,r=MODES[int(rng.integers(5))]
    return spec(mode,rng.choice(GAINS,8).tolist(),r)


def fit(x,y):
    history(x,y,len(x))
    q,c=measure(solve,x,y)
    options={m:(q[m],c) for m in POOL}
    options['start']=measure(spec,'memoryless',[4]*8,0)
    options['random']=measure(randomize,len(x))
    options['joint']=(q['joint']['spec'],c)
    rows={}
    for m,(v,fee) in options.items():
        val,bill=measure(emit,v)
        rows[m]=dict(val,fit=fee,release=bill,cost=total(fee,bill))
    return rows,dict(pool=q,cost=c,prefix=digest(canonical([x,y])))


def unit(t):
    x,y=t['x'],t['y']
    require(t['sha']==digest(canonical([x,y])),'tape')
    logs,arms={},{}
    for n,tag in ((16,''),(32,'-cold')):
        (v,notes),bill=measure(fit,x[:n],y[:n])
        logs[str(n)]=dict(notes,all=bill)
        arms.update({m+tag:z for m,z in v.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],logs=logs,arms=arms)


def audit(t,source):
    v,c=measure(unit,t)
    seals={}
    for p,z in v['logs'].items():
        require(z['pool']==source['logs'][p]['pool'] and z['prefix']==source['logs'][p]['prefix'],'laws')
        seals[p]=digest(canonical(z['pool']))
    require(all(q['raw']==source['arms'][m]['raw'] for m,q in v['arms'].items()),'release')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,actions=0,seals=seals)


if __name__=='__main__':
    for b in sys.argv[1:] or BUYERS:
        if b.startswith('again-'):
            tape,fits=read('tapes-'+b[6:]),read('fit-'+b[6:])
            archive('fit-'+b,lambda g,k:audit(tape[g,k],fits[g,k]))
        else:
            tape=read('tapes-'+b)
            archive('fit-'+b,lambda g,k:unit(tape[g,k]))
