"""Change a pair of actual operands and refit on immutable evidence."""
import json
import numpy as np
from lab.graph import Program
from . import grade,host,exposure
from .compile import emit
from .records import measure,total,require,read,archive,digest


def edit(v,kind):
    require(kind in ('original','removed','sham','restored'),'edit')
    raw=v['raw']
    require(digest(raw.encode())==v['sha'],'parent')
    if kind=='restored':
        return emit(v['s']),None
    info={key:v[key]for key in ('s','raw','sha','bytes','cells','nodes','charge')}
    if kind=='original' or len(v['s'])==1:
        return info,None
    obj=json.loads(raw)
    ops=obj['nodes']
    j=next(i for i,u in enumerate(ops)if u[0]=='affine')
    a,b=ops[j][1],ops[j+1][2]
    require(a!=b and ops[j]==['affine',a,8,0] and ops[j+1]==['combine',j,b],'pair')
    ops[j][1],ops[j+1][2]=(a,a)if kind=='removed'else (b,a)
    new=Program(obj).dump()
    require(raw!=new,'rewiring')
    info.update(raw=new,sha=digest(new.encode()),bytes=len(new))
    return info,[j,a,b]


def unit(t,v):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    y=np.asarray([z for _,z in goals]).ravel()
    arms={}
    for kind in ('original','removed','sham','restored'):
        (b,wire),fee=measure(edit,v,kind)
        charge=total(v['cost'],fee)
        scores={n:grade.one(t,dict(b,cost=charge),n,goals)for n in (16,32)}
        z=np.frombuffer(bytes.fromhex(scores[16]['features']),np.uint8).astype(int)
        ref=z if kind=='original' else np.frombuffer(
            bytes.fromhex(arms['original']['scores'][16]['features']),np.uint8)
        first=np.flatnonzero(z!=ref)
        if kind in ('sham','restored'):
            require(not len(first),'preserve behavior')
        if kind=='restored':
            require(v['raw']==b['raw'],'restore')
        arms[kind]=dict(body=b,wire=wire,fee=fee,charge=charge,scores=scores,
                        first=int(first[0]) if len(first) else -1,
                        free=int(exposure.counts(z,y).max(1).sum()))
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    tapes,base=read('buy-cover'),read('alt-cover')
    archive('cuts',lambda g,k:unit(tapes[g,k],base[g,k]['arms']['rival']))
