"""Conditional program generation from ordered survey replies and paid practice."""
from functools import lru_cache
import numpy as np
import sys
import torch
from lab.waypoint import build
from .train import load_net
from .grammar import derive,masks,ranking
from .links import simple
from .solve import emit
from .records import FIRST,read,archive,digest,canonical,measure,require
from .port import history,prices

LEVELS={'init':('live',0),'hundred':('live',100),'thousand':('live',1000),
        'live':('live',10000),'scramble':('scramble',10000)}
ARMS=(*LEVELS,'uniform','prior','fill','score','first')


def combine(fees):
    return dict(cpu=sum(c['cpu'] for c in fees),wall=sum(c['wall'] for c in fees),
                kib=max(c['kib'] for c in fees))


def encode(spec):
    if spec['kind']!='program':
        return emit(spec)
    v=build(spec['code'],spec['field'])
    raw=v.dump()
    return dict(spec=spec,raw=raw,sha=digest(raw.encode()),nodes=len(v.ops),cells=len(v.initial),
        units=len(v.ops)+sum(len(z[2]) for z in v.ops if z[0]=='gather'))


def prepare(x,y):
    control=simple(x,y)
    if control:
        return control,None
    options=derive(x,y)
    labels=np.array([z[1] for z in options])
    fixed=masks(labels,len(x))
    # Many structurally distinct choices coincide on the paid path.
    subset,inv=np.unique(fixed,axis=0,return_inverse=True)
    return None,(options,labels,subset,inv)


def propose(data,net):
    options,labels,frames,inv=data
    with torch.no_grad():
        grid=torch.from_numpy(frames.reshape(-1,24,24)).float()
        logits=.5*(net(grid)-net(-grid))
    raw=logits.numpy().reshape(frames.shape)
    scores,fields=ranking(frames,raw)
    loss=scores[inv]
    return int(loss.argmin()),fields[inv],dict(loss=loss.tolist(),logits=digest(raw.tobytes()),
               evaluated=len(grid)*2,fill=[np.packbits(v).tobytes().hex() for v in fields[inv]])


def conventional(data,n):
    options,labels,frames,inv=data
    values=np.array([z[2] for z in options])
    best=int(np.argmin([z[0]['energy'] for z in options]))
    rng=np.random.default_rng(237883+n)
    pick=int(rng.integers(len(options)))
    random=np.where(labels==0,rng.integers(2,size=labels.shape),labels>0)
    return (best,(values>0).astype(np.int8)),(pick,random.astype(np.int8))


def fit(a,d,models,charges):
    (control,data),common=measure(prepare,a,d)
    if control:
        return {m:(control,common) for m in ARMS},dict(control=control,common=common)
    options,labels,subset,inv=data
    (prior,random),base=measure(conventional,data,len(a))
    indices={'prior':prior,'uniform':random}
    costs={m:[common,base] for m in indices}
    log=dict(common=common,base=base,candidates=[z[0] for z in options],
             sharing=inv.tolist(),net={})
    for m,(net,h) in models.items():
        (i,f,info),c=measure(propose,data,net)
        log['net'][m]=dict(info,hash=h,cost=c,load=charges[m])
        indices[m]=(i,f)
        costs[m]=[common,charges[m],c]
    i,f=indices['live']
    indices.update(fill=(prior[0],f),score=(i,prior[1]),first=(0,f))
    for m in ('fill','score','first'):
        costs[m]=costs['live']+[base]
    arms={}
    log['choices']={}
    for m,(i,f) in indices.items():
        spec=dict(kind='program',code=options[i][0]['code'],field=f[i].astype(int).tolist())
        arms[m]=(spec,combine(costs[m]))
        log['choices'][m]=i
    return arms,log


@lru_cache(1)
def locked(group):
    models={}
    costs={}
    for m,(kind,n) in LEVELS.items():
        models[m],costs[m]=measure(load_net,group,kind,n)
    return models,costs


def unit(t,group):
    x,y=t['x'],t['y']
    history(x,y,32)
    require(t['sha']==digest(canonical([x,y])) and t['prices']=={str(n):prices(n) for n in (16,32)},'tape')
    models,charges=locked(group)
    arms,log={},{}
    for n,tag in [(16,''),(32,'-cold')]:
        a,d=x[:n],y[:n]
        (specs,info),cost=measure(fit,a,d,models,charges)
        log[str(n)]=dict(info,prefix=digest(canonical([a,d])),full=cost)
        for m,(spec,fee) in specs.items():
            v,e=measure(encode,spec)
            arms[m+tag]=dict(v,fit=fee,emission=e,cost=combine([fee,e]))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,log=log)


def stable(t):
    logs={n:{k:v for k,v in o.items() if k not in ('full','common','base','net')}
          for n,o in t['log'].items()}
    for n,v in logs.items():
        v['net']={m:{k:x for k,x in data.items() if k not in ('load','cost')}
                  for m,data in t['log'][n].get('net',{}).items()}
    return digest(canonical([t['sha'],logs,{m:v['sha'] for m,v in t['arms'].items()}]))


def audit(t,source,group):
    v,c=measure(unit,t,group)
    require(stable(v)==stable(source),'chronology or inference')
    return dict(g=v['g'],k=v['k'],sha=v['sha'],actions=0,seal=stable(v),cost=c)


if __name__=='__main__':
    for b in sys.argv[1:]:
        if b.startswith('again-'):
            old=read('learn-'+b[6:])
            tapes=read('tapes-'+b[6:])
            archive('learn-'+b,lambda g,k:audit(tapes[g,k],old[g,k],g-FIRST))
        else:
            tapes=read('tapes-'+b)
            archive('learn-'+b,lambda g,k:unit(tapes[g,k],g-FIRST))
