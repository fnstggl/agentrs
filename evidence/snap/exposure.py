"""Prior access, exact short intervention, and upper bounds for restricted features."""
from math import ceil,log
import numpy as np
from . import port,grade,host
from .records import archive,measure,require
from .compile import emit


def upper(a,b):
    return int(np.bincount(2*a.ravel()+b.ravel(),minlength=4).reshape(2,2).max(1).sum())/a.size


def prepare(s):
    # Home and each position that reaches a new latent handle from reset.
    r={}
    for q in range(256):
        v,i=next(host.evolve(s,[q]))
        r.setdefault(i,q)
    return r


def paired(s):
    seeds=prepare(s)
    require(len(seeds)==len(s[2]),'reachable')
    for q in range(256):
        words=[[j,q,0,0]for j in seeds.values()]
        ys=[list(host.evolve(s,x))[1][0]for x in words]
        if max(ys)>min(ys):
            chosen=[words[ys.index(v)]for v in (0,1)]
            v=grade.bits(emit(s)['raw'],chosen)
            instant=grade.bits(emit([0,0,s[2]])['raw'],chosen)
            require(v[:,1].tolist()==[0,1] and instant[0,1]==instant[1,1],'memory')
            return dict(pair=chosen,instant=instant.tolist(),actual=v.tolist(),reachable=seeds)
    raise ValueError('invisible capture')


def trial(g,k):
    spec,rev=host.device(g,k)
    goals=host.goals(g,k)
    x=np.vstack([np.asarray(u)for u,_ in goals])
    y=np.vstack([np.asarray(z)for _,z in goals])
    f,c=[host.device(g,j)for j in ('Nearest','Capture')]
    require(all(host.answer(f,w)==host.answer(c,w)for w in port.OPEN),'openings')
    choices={'old':[8,0,[]],'truth':spec}
    if k=='Capture':
        choices['instant']=f[0]
    models={}
    for name,s in choices.items():
        v=emit(s)
        z=grade.bits(v['raw'],x)
        if name=='truth':
            require(np.array_equal(z^rev,y),'reference')
        models[name]=dict(upper=upper(z,y),artifact=v['sha'],cells=v['cells'],
                          nodes=v['nodes'],charge=v['charge'],bytes=v['bytes'])
    collision=None
    if k in ('Nearest','Capture'):
        q=np.arange(256).reshape(256,1)
        a,b=[grade.bits(emit(s)['raw'],q).ravel()for s in (choices['old'],spec)]
        for bit in (0,1):
            if len(set(b[a==bit]))==2:
                collision=[int(np.flatnonzero((a==bit)&(b==u))[0])for u in (0,1)]
                break
        require(collision,'starting alias')
    # An arbitrary memoryless map of the entire current coordinate.
    count=np.bincount(2*x.ravel()+y.ravel(),minlength=512).reshape(256,2)
    limit=2*log(2*50000/.05)
    return dict(g=g,k=k,graphs=models,collision=collision,
                probe=paired(spec) if k=='Capture' else None,
                point_ceiling=int(count.max(1).sum())/y.size,
                sentinel=int(((y^1)==y).sum()),n=[ceil(limit/x**2)for x in (1/24,.02,.01)])


def unit(g,k):
    r,c=measure(trial,g,k)
    return dict(r,cost=c)


if __name__=='__main__':
    archive('exposure',unit)
