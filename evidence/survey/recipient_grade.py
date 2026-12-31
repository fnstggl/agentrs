"""Evaluate rebound fragments by executing the delivered program under a new display."""
import numpy as np
from .host import goals,measure as respond
from .rebind import START,LIFT,receiver
from .records import read,measure,archive,eligible,digest,require,canonical
from .grade import grade_one
from lab.traverse import execute


def inspect(t):
    g,k=t['g'],t['k']
    env=receiver(g,k)
    x=goals(g)
    y=np.array([respond(env,w) for w in x])
    require(t['sha']==digest(canonical([t['x'],t['y']])) and
            [respond(env,w) for w in t['x']]==t['y'],'order')
    result={}
    for n in (4,8,16):
        arms={}
        for m,v in t['stages'][str(n)].items():
            raw=v['raw'].replace('@move@',LIFT)
            require(digest(raw.encode())==v['sha'],'binding')
            z=execute(raw,x)
            train=execute(raw,t['x'][:n])
            ok=eligible(v['cost']) and eligible(t['cost'],10)
            q=grade_one(train,z,t['y'][:n],y,ok)
            require(not q['paid_wrong'],'transfer')
            arms[m]=dict(q,artifact=v['sha'],used=v['info']['used'],selected=v['info']['selected'])
        require(arms['intact']==arms['restored'],'restoration')
        result[str(n)]=arms
    return dict(target=digest(canonical([x,y.tolist()])),scores=result)


def unit(t):
    result,cost=measure(inspect,t)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=cost,**result)


if __name__=='__main__':
    t=read('recipient',START)
    archive('transfer',lambda g,k:unit(t[g,k]),first=START)
    grades=read('transfer',START)
    for k in ('Flat','Flip','Key','Lag','Run'):
        for n in (4,8,16):
            a=[q['scores'][str(n)] for (_,h),q in grades.items() if h==k]
            print(k,n,[sum(t[m]['hits'] for t in a) for m in
                  ('intact','deleted','wrong','misleading')],sum(t['intact']['used'] for t in a))
