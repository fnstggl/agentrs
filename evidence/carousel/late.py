"""Late block and actual paid disagreement, including a fresh distinct rebuild."""
from . import grade,host,revised,challenge
from .records import require,read,archive,digest,canonical,FIRST
import numpy as np


def tape(t,m):
    x,y=t['x'],t['y']
    if m=='repeat':
        x,y=x[:16]*2,y[:16]*2
    elif m in ('empty','suppress'):
        n=16 if m=='empty' else 24
        x,y=x[:n]+x[:1]*(32-n),y[:n]+y[:1]*(32-n)
    elif m=='early':
        x,y=x[:16],y[:16]
    return dict(t,x=x,y=y,sha=digest(canonical([x,y])))


def first(t,v,offset):
    a=(grade.counts(v['raw'],t['x'])+offset)%7
    idx=np.flatnonzero(a!=t['y'])
    if idx.size:
        j=int(idx[0])
        return dict(order=j+1,word=t['x'][j],forecast=int(a[j]),actual=t['y'][j])


def unit(t):
    goals=host.goals(t['installation'],t['k'])
    start=tape(t,'early')
    records={}
    for m in ('early','true','audit','empty','repeat','suppress'):
        z=tape(t,m)
        f=challenge.compete(z['x'],z['y'])
        seq,v=revised.select(t['g']-FIRST,f['medoid'],z['x'],z['y'],('learned',))
        items={'learned':v['learned'],**f}
        if m=='early':
            original=items
        if m=='true':
            items.update({'frozen-'+k:w for k,w in original.items()})
        n=len(z['x'])
        scores={k:grade.one(z,w,n,goals)for k,w in items.items()}
        records[m]=dict(sha=z['sha'],path=seq['learned'],programs=items,grades=scores)
    for k in original:
        require(all(records['true']['grades'][k][f]==records['audit']['grades'][k][f]
                    for f in ('artifact','prediction','head','hits')),'restart')
    errors={k:first(t,w,records['early']['grades'][k]['head'])for k,w in original.items()}
    return dict(g=t['g'],k=t['k'],installation=t['installation'],sha=t['sha'],
                first=errors,branches=records)


if __name__=='__main__':
    v=read('buy-late')
    archive('late',lambda g,k:unit(v[g,k]))
