"""Fresh-process relation deployment. Public constants decode two repeated JSON arrays."""
import sys
import numpy as np
from lab.relative import build,STEP,CHANGE
from lab.traverse import execute,build as control
from .records import read,archive,digest,canonical,require,measure,eligible
from .grade import grade_one
from .release import REFERENCE
from .port import prices

MOVE=canonical(STEP).decode()
LOOK=canonical(list(CHANGE)).decode()


def unpack(raw):
    return raw.replace('@move@',MOVE).replace('@change@',LOOK)


def triangle(v):
    from .links import DIST
    from lab.relative import LIMITS
    w=np.asarray(v['values'])
    a,b=w[:,None],w[None,:]
    tau=np.asarray(v['tau'])[np.searchsorted(LIMITS,DIST)]
    changes=np.where((abs(a)==31)|(abs(b)==31),(a>0)!=(b>0),a*b< -tau)
    require(np.array_equal(changes,changes.T) and not np.diag(changes).any(),'distance')
    for i in range(1,576):
        error=(changes[i]!=changes[0])!=changes[0,i]
        if error.any():
            j=int(error.argmax())
            return dict(sites=[0,i,j],bits=[int(changes[0,i]),int(changes[i,j]),int(changes[0,j])])
    return None


def grade(t,stage,goal,oracle,old):
    x,y=t['x'],t['y']
    require(t['sha']==digest(canonical([x,y]))==stage['sha']==old['sha'] and
            t['prices']=={str(n):prices(n) for n in (16,32)},'source')
    target=np.asarray(goal['y'])
    cache,arms,witness={},{},{}
    def run(raw):
        return execute(raw,x),execute(raw,goal['x'])
    for m,a in stage['arms'].items():
        cold=m.endswith('-cold')
        n=32 if cold else 16
        parent=old['arms']['live'+('-cold' if cold else '')]
        info=stage['log'][str(n)]
        require(parent['sha']==info['parent'] and info['prefix']==digest(canonical([x[:n],y[:n]])),
                'parent')
        raw=unpack(a['raw'])
        h=digest(raw.encode())
        s=a['spec']
        if 'code' in s:
            require(s['code']==parent['spec']['code'],'reference')
            point=(np.array(s['values'])>0).astype(int).tolist()
            if not s['blank']:
                require(point==parent['spec']['field'],'point rule')
            vm=build(**s)
            law=s['code']==REFERENCE.get(oracle['kind'])
            if m in ('direct','direct-cold'):
                witness[str(n)]=triangle(s)
        else:
            vm=control(**s)
            law=s['kind']==oracle['kind']
        require(h==a['sha'] and raw==vm.dump(),'program')
        if h not in cache:
            cache[h]=measure(run,raw)
        (train,z),_=cache[h]
        ok=eligible(t['cost'],10) and eligible(a['cost'])
        arms[m]={}
        for n in ([32] if cold else [16,32]):
            q,c=measure(grade_one,train[:n],z,y[:n],target,ok)
            arms[m][str(n)]=dict(q,artifact=h,cost=c,wrong=None,law=law)
            if n==16 or cold:
                require(not q['paid_wrong'],'fit')
    for tag in ('','-cold'):
        a=arms['direct'+tag]['32']
        require(a['artifact']==arms['restore'+tag]['32']['artifact'] and
                a['prediction']==arms['sham'+tag]['32']['prediction']==arms['restore'+tag]['32']['prediction'],
                'interventions')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,triangles=witness,
                execution={h:c for h,(_,c) in cache.items()})


if __name__=='__main__':
    goals=read('goals')
    for b in sys.argv[1:]:
        t,s,o,a=[read(stage+'-'+b) for stage in ('tapes','relation','plain','learn')]
        archive('grade-relation-'+b,lambda g,k:grade(t[g,k],s[g,k],goals[g,k],
                                    o[g,k]['arms']['oracle']['spec'],a[g,k]))
