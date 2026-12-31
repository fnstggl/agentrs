"""Counterfactual intervention targets using measured future displays. No simulator labels."""
from io import BytesIO
import json,sys
import numpy as np
from .edits import flags,target,parents,bank,descriptors,estimate,apply,count
from .practice import block
from .records import CACHE,canonical,digest,measure,pack,commit_once,path,require

BASE=CACHE/'values'


def example(x,y,seed):
    v=flags(x)
    gold=target(y)
    f=bank(v)
    z,t=v[:,:16],gold[:16]
    rows,errors=parents(z,t)
    rng=np.random.default_rng(seed)
    order=np.argsort(errors,kind='stable')
    chosen=order[:12]
    if len(order)>12:
        chosen=np.concatenate([chosen,rng.choice(order[12:],min(len(order)-12,12),replace=False)])
    sample=rows[chosen]
    feats=descriptors(z,t,sample)
    costs=[]
    picks=[]
    for j in range(3):
        ids,loss,baseline=estimate(z,t,sample,f[:,:16],j)
        prediction=apply(v[:,16:],sample,ids,f[:,16:],j)
        held=count(prediction^gold[16:])
        costs.append(held)
        picks.append(np.stack((ids,loss,baseline),1))
    return dict(features=feats,loss=np.stack(costs,1),edits=np.stack(picks,1),rows=sample,
                coverage=np.array([[len(order),len(sample)]],dtype=np.int32))


def examples(x,y,h,b):
    data=[example(a,v,[4927,h,b,i]) for i,(a,v) in enumerate(zip(x,y))]
    return {k:np.concatenate([d[k] for d in data]) for k in data[0]}


def entries(h,b):
    out=BASE/str(h)
    out.mkdir(parents=True,exist_ok=True)
    p=out/f'{b}.npz'
    if not p.exists():
        x,y,receipt=block(h,b)
        r,c=measure(examples,x,y,h,b)
        info=dict(h=h,b=b,history=receipt['sha'],cost=c,
                  seals={k:digest(v.tobytes()) for k,v in r.items()})
        buf=BytesIO()
        np.savez(buf,**r,record=canonical(info))
        commit_once(p,buf.getvalue())
    with np.load(p,allow_pickle=False) as f:
        info=json.loads(f['record'].item())
        rows={k:f[k] for k in info['seals']}
    require((h,b)==(info['h'],info['b']) and all(digest(v.tobytes())==info['seals'][k]
            for k,v in rows.items()),'values')
    return rows,info


def report(h,b):
    d,r=entries(h,b)
    return dict(r,sizes=d['coverage'].tolist(),outcomes=d['loss'].sum(0).tolist(),
                kept=(d['edits'][:,:,0]==-1).sum(0).tolist())


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        for b in range(11):
            report(h,b)
        print('values',h,flush=True)
    if len(sys.argv)==1:
        commit_once(path('values'),pack([[report(h,b) for b in range(11)] for h in range(8)]))
