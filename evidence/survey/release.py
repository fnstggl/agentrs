"""D01 execution after construction. The learner cannot read the grading goals."""
import sys
import numpy as np
from lab.waypoint import build as compile_program
from lab.traverse import execute,build
from .grade import grade_one
from .records import archive,read,measure,eligible,digest,canonical,require
from .port import history,prices

REFERENCE={'lag':[1,1,1,1],'run':[0,1,1,0]}


def grade(t,goal,stage,truth):
    x,y=t['x'],t['y']
    history(x,y,32)
    require(t['sha']==digest(canonical([x,y]))==stage['sha'] and
            t['prices']=={str(n):prices(n) for n in (16,32)},'tape')
    g,k=t['g'],t['k']
    require(all((g,k)==(q['g'],q['k']) for q in (goal,stage)),'target')
    target=np.asarray(goal['y'])
    cache,arms={},{}
    def run(raw):
        return execute(raw,x),execute(raw,goal['x'])
    for m,v in stage['arms'].items():
        cold=m.endswith('-cold')
        n=32 if cold else 16
        info=stage['log'][str(n)]
        require(info['prefix']==digest(canonical([x[:n],y[:n]])),'fit')
        spec=v['spec']
        law=spec['kind']==truth['kind']
        if spec['kind']=='program':
            vm=compile_program(spec['code'],spec['field'])
            law=spec['code']==REFERENCE.get(truth['kind'])
            if 'choices' in info:
                name=m.removesuffix('-cold')
                pick=info['choices'][name]
                require(spec['code']==info['candidates'][pick]['code'],'choice')
                if name in ('live','init','hundred','thousand','scramble','fill','first'):
                    weights=name if name not in ('fill','first') else 'live'
                    require(info['net'][weights]['fill'][pick]==np.packbits(spec['field']).tobytes().hex(),
                            'selected field')
        else:
            vm=build(**spec)
        lock=digest(v['raw'].encode())
        require(lock==v['sha'] and vm.dump()==v['raw'],'artifact')
        if lock not in cache:
            cache[lock]=measure(run,v['raw'])
        (train,z),_=cache[lock]
        wrong=None
        if 'field' in truth and 'field' in spec:
            h=int(np.count_nonzero(np.asarray(spec['field'])!=truth['field']))
            wrong=min(h,576-h)
        ok=eligible(t['cost'],10) and eligible(v['cost'])
        arms[m]={}
        for n in ([32] if cold else [16,32]):
            metrics,cost=measure(grade_one,train[:n],z,y[:n],target,ok)
            arms[m][str(n)]=dict(metrics,artifact=lock,cost=cost,wrong=wrong,law=law)
    return dict(g=g,k=k,sha=t['sha'],arms=arms,execution={h:c for h,(_,c) in cache.items()})


if __name__=='__main__':
    s=sys.argv[1]
    goals=read('goals')
    for b in sys.argv[2:]:
        data=read('tapes-'+b)
        fits=read(s+'-'+b)
        ref=read('plain-'+b)
        archive('grade-'+s+'-'+b,lambda g,k:grade(data[g,k],goals[g,k],fits[g,k],
                    ref[g,k]['arms']['oracle']['spec']))
