"""A paid-consistency override. Preserve every original deployment separately."""
import numpy as np
from . import host,grade
from .records import measure,total,read,require,archive,eligible
from .compile import emit


def check(x,y):
    s=[0,[list(range(8))for _ in range(6)]]
    v=emit(s)
    unshifted=grade.endpoints(v['raw'],x)
    matches=[int(np.array_equal(np.roll(unshifted,j,axis=1),y)) for j in range(2)]
    return v,matches


def unit(t):
    goal=host.goals(t['installation'],t['k'])
    steps={}
    for n in (3,4):
        x,y=t['x'][:n],t['y'][:n]
        (direct,matches),cost=measure(check,x,y)
        actual={}
        tape=dict(x=x,y=y,ok=eligible(total(*t['bills'][:n])))
        for m,f in t['steps'][str(n)]['arms'].items():
            orig=emit(f['spec'])
            require(orig['sha']==f['result']['artifact'],'original')
            v=direct if any(matches) else orig
            mark=grade.one(tape,dict(v,cost=total(cost,f['cost'])),n,goal)
            if not any(matches):
                require(mark['prediction']==f['result']['prediction'],'unchanged')
            actual[m]=dict(cost=total(cost,f['cost']),result=mark)
        steps[n]=dict(matches=matches,check=cost,arms=actual)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],steps=steps)


if __name__=='__main__':
    data=read('reuse')
    archive('guard',lambda g,k:unit(data[g,k]))
