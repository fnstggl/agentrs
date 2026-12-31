"""Allow posterior methods the newly tested spatial rule on every tape."""
import sys
import numpy as np
from lab.traverse import execute,build as basic
from lab.relative import build
from .port import history,prices
from .records import read,archive,measure,digest,canonical,require,eligible
from .solve import emit
from .relation_grade import unpack
from .release import REFERENCE
from .grade import grade_one,BUYERS
from .phase_relation import solve


def unit(t,old):
    from .relate import release
    arms,log={},{}
    for n,tag in [(16,''),(32,'-cold')]:
        a,d=t['x'][:n],t['y'][:n]
        (spec,info),fee=measure(solve,a,d)
        require(spec['phase']==old['arms']['phase'+tag]['spec'] and
                info['phase']==old['log'][str(n)]['phase'],'conditional reconstruction')
        for m,s in [('marginal',spec['prior']),('projected',spec['projected'])]:
            f=emit if 'kind' in s else release
            v,c=measure(f,s)
            bill=dict(cpu=fee['cpu']+c['cpu'],wall=fee['wall']+c['wall'],kib=max(fee['kib'],c['kib']))
            arms[m+tag]=dict(v,fit=fee,emission=c,cost=bill)
        log[str(n)]=dict(prefix=digest(canonical([a,d])),**info)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,log=log)


def check(t,stage,goal,truth):
    x,y=t['x'],t['y']
    history(x,y,32)
    require(t['sha']==stage['sha']==digest(canonical([x,y])) and
            t['prices']=={str(n):prices(n) for n in (16,32)},'tape')
    arms,cache={},{}
    target=np.asarray(goal['y'])
    def run(s):
        return execute(s,x),execute(s,goal['x'])
    for m,a in stage['arms'].items():
        cold=m.endswith('-cold')
        n=32 if cold else 16
        require(stage['log'][str(n)]['prefix']==digest(canonical([x[:n],y[:n]])),'inputs')
        spec=a['spec']
        if 'code' in spec:
            vm=build(**spec)
            law=spec['code']==REFERENCE.get(truth['kind'])
        else:
            vm=basic(**spec)
            law=spec['kind']==truth['kind']
        raw=unpack(a['raw'])
        h=digest(raw.encode())
        require(h==a['sha'] and vm.dump()==raw,'identity')
        if h not in cache:
            cache[h]=measure(run,raw)
        (train,z),_=cache[h]
        ok=eligible(t['cost'],10) and eligible(a['cost'])
        arms[m]={}
        for n in ([32] if cold else [16,32]):
            q,c=measure(grade_one,train[:n],z,y[:n],target,ok)
            arms[m][str(n)]=dict(q,artifact=h,cost=c,wrong=None,law=law)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,execution={h:c for h,(_,c) in cache.items()})


if __name__=='__main__':
    job=sys.argv[1]
    for b in sys.argv[2:] or BUYERS:
        tapes=read('tapes-'+b)
        if job=='fit':
            phase=read('phase-'+b)
            archive('project-'+b,lambda g,k:unit(tapes[g,k],phase[g,k]))
        else:
            require(job=='grade','job')
            fits,goals,ref=read('project-'+b),read('goals'),read('plain-'+b)
            archive('grade-project-'+b,lambda g,k:check(tapes[g,k],fits[g,k],goals[g,k],
                ref[g,k]['arms']['oracle']['spec']))
