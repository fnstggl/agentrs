"""Score committed D01 maps under two fresh sign fits and equal costs."""
import sys
import numpy as np
from lab.traverse import execute,fit,build
from .records import read,require,canonical,digest,measure,archive,eligible
from .port import history,prices

BUYERS=('scatter','strips','mesh','adapt','rival')


def code(z):
    return digest(z.astype(np.int8).tobytes())


def grade_one(train,z,y,target,ok):
    sign=fit(train,y)
    predicted=sign*z
    good=predicted==target
    require(good.shape==(128,24) and z.min()>=1 and z.max()<=2,'range')
    confusion=np.bincount((2*(z-1)+np.abs(target)-1).ravel(),minlength=4).reshape(2,2)
    def count(v):
        return int(v.sum()) if ok else 0
    return dict(ok=ok,head=sign,hits=count(good),q=count(good)/3072,iid=count(good[:64]),
               persistence=count(good[64:]),whole=count(good.all(1)),inverse=count(-predicted==target),
               paid_wrong=int(np.count_nonzero(sign*train!=y)),
               head_floor=3072-int(confusion.max(1).sum()),confusion=confusion.tolist(),
               training=code(train),raw=code(z),prediction=code(predicted))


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
        if m not in ('oracle','flat'):
            require(stage['log'][str(n)]['prefix']==digest(canonical([x[:n],y[:n]])),'fit')
        lock=digest(v['raw'].encode())
        spec=v['spec']
        require(v['sha']==lock and build(**spec).dump()==v['raw'],'artifact')
        if lock not in cache:
            cache[lock]=measure(run,v['raw'])
        (train,z),_=cache[lock]
        wrong=None
        if 'field' in truth and 'field' in spec:
            h=int((np.asarray(spec['field'])!=truth['field']).sum())
            wrong=min(h,576-h)
        ok=eligible(t['cost'],10) and eligible(v['cost'])
        arms[m]={}
        for n in ([32] if cold else [16,32]):
            metrics,cost=measure(grade_one,train[:n],z,y[:n],target,ok)
            arms[m][str(n)]=dict(metrics,artifact=lock,cost=cost,wrong=wrong,law=spec['kind']==truth['kind'])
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
