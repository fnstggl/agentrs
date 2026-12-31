"""A fresh recipient, display, binding and goal set."""
import numpy as np
from lab.condition import execute
from .bind import START,recipient
from .host import monitor
from .grade import score
from .records import archive,read,measure,eligible,require,canonical,digest
from .freeze import rebuild


def evaluate(t):
    g,k=t['g'],t['k']
    env=recipient(g,k)
    x=np.random.default_rng(g+200000).integers(36,size=(128,24)).tolist()
    goal=dict(z=[monitor(env,w) for w in x],a=env['a'],b=env['b'])
    rows={}
    cache={}
    for n in (4,8,16):
        a,d=t['x'][:n],t['y'][:n]
        entry=t['fits'][str(n)]
        require(entry['details']['prefix']==digest(canonical([a,d])),'prices')
        out={}
        for m,v in entry['arms'].items():
            h=v['sha']
            raw=rebuild(v)['raw']
            if h not in cache:
                cache[h]=execute(raw,x)
            ok=eligible(t['cost'],10) and eligible(v['cost'])
            q=score(execute(raw,a),cache[h],d,goal,ok)
            out[m]=dict(q,artifact=h,index=v['choice'])
        require(out['intact']==out['restored'],'reinstatement')
        rows[str(n)]=out
    return dict(scores=rows,goal=digest(canonical([x,goal])))


def unit(t):
    r,c=measure(evaluate,t)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,**r)


if __name__=='__main__':
    data=read('recipient',START)
    archive('transfer',lambda g,k:unit(data[g,k]),start=START)
