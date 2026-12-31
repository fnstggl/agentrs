"""Independent reconstruction of the retained-program practice receipts."""
from collections import Counter
from ctypes import CDLL,c_int,c_void_p
import gzip
from itertools import permutations
import json
import os
from pathlib import Path
import sys

import numpy as np
from afterglow.review import practice_check as pc

check=pc.check
digest=pc.digest


def engine():
    lib=CDLL(os.environ.get('AFTERGLOW_RETAINED_LIB','work/.cache/afterglow/retained_local.so'))
    lib.retained_local.argtypes=[c_int]+[c_void_p]*6
    lib.retained_local.restype=None
    return lib


def read(name,h):
    return json.loads(gzip.decompress(Path('afterglow',f'{name}-{h}.json.gz').read_bytes()))


def restart(h,e,simulate):
    n=int(e['b'])
    x,rng=pc.draw_context(h,n)
    check(x.astype('<i2').tobytes().hex()==e['x'],'questions')
    y=np.frombuffer(bytes.fromhex(e['paid']),'<f8').reshape(100,4,6)
    check(np.isfinite(y).all(),'readings')
    tags={k:e[k]for k in ('b','x','paid','source','anchor','edits','graphs','features','forecast')}
    check(digest(tags)==e['pre'],'practice prefix')
    pi=np.array(list(permutations(range(5))),dtype='i4')
    row=np.concatenate([pi[rng.integers(120,size=(100,128))],
                        rng.integers(1,4,size=(100,128,5))],axis=-1)
    taps=(rng.integers(1,5,size=(100,128,5))+np.arange(5))%5
    taps[:,::2]=0
    mode=np.tile([2,3],(100,64))[:,:,None]
    start=np.concatenate([mode]+[row]*8+[taps],axis=-1).astype('i4')
    check(digest(start.tobytes())==e['source']['hypotheses'],'random bank')
    z=simulate(start,x[:,:4])
    pred=pc.apply(pc.adjust(z,y),z)
    residual=np.square(pred-y.reshape(100,1,24)).sum(-1)
    choice=residual.argmin(axis=-1)
    check(np.array_equal(choice,e['source']['selection']) and
          digest(residual.tobytes())==e['source']['scores'],'first minimum')
    a=start[np.arange(100),choice]
    check(digest(a.tobytes())==e['anchor'],'anchor bytes')
    return x,y,a,rng


def paths(lib,x,y,a):
    xx=np.array(x[:,:4],dtype=np.int32,order='C')
    visits=np.empty((100,37,86),dtype=np.int32)
    trace=np.empty((100,4,200),dtype=np.int32)
    best=np.empty((100,4))
    check(xx.shape==y.shape==(100,4,6) and a.shape==(100,86) and
          xx.min()>=0 and xx.max()<1024 and a.min()>=0 and a.max()<=4 and
          a.dtype==np.int32 and y.dtype==np.float64 and a.flags.c_contiguous and
          y.flags.c_contiguous,'native inputs')
    lib.retained_local(len(a),*(v.ctypes.data for v in (xx,y,a,trace,visits,best)))
    winners=best.argmin(1)
    k=np.arange(100)
    visits[k,0],visits[k,winners]=visits[k,winners].copy(),visits[k,0].copy()
    keep=np.zeros((100,37),bool)
    for i,v in enumerate(visits):
        first={}
        for j,t in enumerate(v):
            first.setdefault(t.tobytes(),j)
        keep[i,list(first.values())]=True
    check(np.all(keep[:,0]) and np.array_equal(visits[:,-1],a),'inclusion')
    return visits,trace,best,keep


def energy(z,y):
    # Minimize e^2 + .35*intercept^2 for both allowed slope signs.
    s=y.sum(axis=-1)
    h=z.sum(axis=-1)
    d=z.shape[2]+.35
    zz=(z*z).sum(-1)-h*h/d
    yy=(y*y).sum(-1)-s*s/d
    zy=(z*y).sum(-1)-h*s/d
    a=np.clip(abs(zy)/np.maximum(zz,1.e-10),.85,1.15)
    value=yy+a*(a*zz-2*abs(zy))
    beta=np.where(zy>0,a,-a)
    c=(s-beta*h)/d
    direct=((z*beta[:,:,None]+c[:,:,None]-y)**2).sum(-1)+.35*c*c
    check(np.allclose(value,direct,rtol=0,atol=1e-7),'profile objective')
    return value


def describe(simulate,visits,keep,x,y):
    z=simulate(visits,x[:,:4])
    head=pc.adjust(z,y)
    residual=pc.apply(head,z)-y.reshape(100,1,24)
    predicted=pc.apply(head,simulate(visits,x[:,4:]))
    cost=energy(z,y.reshape(100,1,24))
    delta=cost-cost[:,:1]
    # Every candidate versus every unique retained predictive hypothesis.
    distances=np.abs(predicted[:,:,None]-predicted[:,None])
    np.minimum(distances,8,out=distances)
    distances=distances.mean(-1)/8
    penalties=[]
    for tau in (np.inf,1.28,5.):
        mass=np.where(keep,np.exp((cost.min(axis=-1,keepdims=True)-cost)/tau),0.)
        mass/=mass.sum(-1,keepdims=True)
        penalties.append((distances*mass[:,None,:]).sum(-1))
    check(np.all(distances[:,0,:]==distances[:,:,0]),'symmetric disagreement')
    raw=z-z[:,:1]
    raw_change=visits!=visits[:,:1]
    q=pc.triangular(residual).mean(-1)
    loss=np.log1p(np.square(residual).mean(-1))
    part=[np.sign(delta)*np.log1p(np.abs(delta)),np.tanh(delta/4),
          loss,q,np.max(abs(residual),axis=-1)/8,abs(head[:,:,0]),head[:,:,1]/4,
          np.abs(raw).mean(-1),(raw!=0).mean(-1),distances[:,:,0],
          raw_change[:,:,1:81].sum(-1)/5,raw_change[:,:,81:].sum(-1)/3]
    raw_feature=np.stack([*part,*penalties],axis=-1)
    dif=raw_feature-raw_feature[:,:1]
    fields=[visits[:,:,0]==3,loss[:,0:1],np.log(keep.sum(-1,keepdims=True)),
            np.minimum(2.,10*distances[:,:,0]),np.exp(-np.maximum(0.,delta)/5)]
    features=np.concatenate([dif]+[dif*item[:,:,None]for item in fields],axis=-1)
    check(np.all(features[:,0]==0),'incumbent')
    return features,predicted,cost,penalties


def batch(h,event,record,lib,simulate,counts):
    x,y,a,rng=restart(h,event,simulate)
    bank,path,minima,valid=paths(lib,x,y,a)
    head=dict(batch=event['b'],tape=event['pre'],visits=digest(bank.tobytes()),
              trace=digest(path.tobytes()),candidates=int(valid.sum()),orders=321600,
              moves=80400)
    for k,v in head.items():
        check(record[k]==v,(h,event['b'],k))
    design,pred,cost,risk=describe(simulate,bank,valid,x,y)
    check(np.max(np.abs(minima.min(1)-cost[:,0]))<1.e-7,'minimum')
    check(np.max(cost[:,0]-cost.min(1))<1.e-7,'bank ranking')
    head.update(scores=digest(cost.tobytes()),feature=digest(design.tobytes()),
                future=digest(pred.tobytes()))
    head['pre']=digest(head)
    for k in ('feature','scores','future','pre'):
        check(head[k]==record[k],(h,event['b'],k))
    later=np.frombuffer(bytes.fromhex(event['reply']),'<f8').reshape(100,1,24)
    value=pc.triangular(pred-later).mean(axis=-1)
    true=value-value[:,:1]
    swap=true.copy()
    for i,v in enumerate(valid):
        idx=np.nonzero(v)[0][1:]
        order=rng.permutation(len(idx))
        swap[i,idx]=true[i,idx[order]]
        check(np.array_equal(np.sort(swap[i,v]),np.sort(true[i,v])),'shuffle')
    check(np.all(swap[:,0]==0),'reference')
    head.update(targets=digest(true.tobytes()),shuffle=digest(swap.tobytes()),
                base=float(value[:,0].mean()),optimal=float(true.max(axis=-1).mean()))
    check(head==record,(h,event['b'],'metadata or returns'))
    counts['cases']+=100
    counts['unique']+=int(valid.sum())
    counts['accepted']+=int((path&1).sum())
    counts['positive']+=int((true[valid]>0).sum())
    counts['negative']+=int((true[valid]<0).sum())
    counts['identical_labels']+=int(((true==swap)&valid).sum())-100
    counts['improvable']+=int((true.max(1)>0).sum())
    counts['only_intermediates_help']+=int(((true[:,4:36].max(1)>0)&(true[:,:4].max(1)==0)&
                                            (true[:,-1]<=0)).sum())
    counts['exact_peak_ties']+=int(((cost==cost[:,:1])&valid).sum())-100
    counts['near_peak_ties']+=int(((abs(cost-cost[:,:1])<1.e-7)&valid).sum())-100
    return design,true,swap,risk,valid,head


def statistics(state,group):
    f,reward,exchange,_,valid,_=group
    x=f[valid]
    y=np.column_stack((reward[valid],exchange[valid]))
    state[:,:90]+=x.T@x
    state[:,90:]+=x.T@y
    return state


def coefficients(s):
    gram=s[:,:90].copy()
    check(np.array_equal(gram,gram.T),'symmetry')
    gram.flat[::91]+=3.
    weights=np.linalg.solve(gram,s[:,90:])
    relative=np.max(np.abs(gram@weights-s[:,90:]))/(1.+np.max(abs(s[:,90:])))
    check(relative<1.e-11,'ridge gradient')
    return weights


def validation(w,d):
    x,t,_,penalties,eligible,_=d
    forecast=x@w
    methods=('learning','exchange','unweighted','medoid','soft')
    results={}
    for kind,scores in zip(methods,[forecast[:,:,0],forecast[:,:,1],*[-u for u in penalties]]):
        chosen=np.argmax(np.where(eligible,scores.round(12),-np.inf),axis=1)
        delta=t[np.arange(100),chosen]
        check(np.all(eligible[np.arange(100),chosen]),'eligibility')
        results[kind]=dict(index=chosen.tolist(),return_mean=float(delta.mean()),
                           deltas=delta.tolist())
    return results


def exercise(h,lib,simulate,folder):
    original=read('practice',h)
    saved=read('retained',h)
    check(saved['h']==original['h']==h and original['end']==saved['source'],'binding')
    bills=[saved['setup']]+[v['cost']for v in saved['receipts']]
    check(len(bills)==102 and saved['new_orders']==0,'extra purchases')
    c={k:sum(v[k]for v in bills)for k in ('cpu','wall')}
    c['kib']=max(v['kib'] for v in bills)
    check(saved['cost']==c and all(min(v.values())>=0 for v in bills),'charges')
    validcounts=Counter()
    held=batch(h,original['valid'],saved['valid'],lib,simulate,validcounts)
    previous=digest(held[-1])
    train=Counter()
    s=np.zeros((90,92))
    summaries={}
    for b,d in enumerate(saved['receipts']):
        check(d['h']==h and d['b']==b and d['parent']==previous,'order')
        if b:
            group=batch(h,original['events'][b-1],d['event'],lib,simulate,train)
            statistics(s,group)
        else:
            check(d['event'] is None,'empty')
        p=coefficients(s)
        check(d['stat']==digest(s.tobytes()) and d['parameter']==digest(p.tobytes()),'weights')
        if b in (0,1,10,100):
            measured=validation(p,held)
            check(d['validation']==measured,'held outcomes')
            summaries[str(b)]={}
            for kind,q in measured.items():
                picks=np.array(q['index'])
                diff=np.array(q['deltas'])
                summaries[str(b)][kind]=[round(q['return_mean'],8),int((picks>0).sum()),
                                          int(((picks>=4)&(picks<36)).sum()),
                                          int((diff>0).sum()),int((diff<0).sum())]
        else:
            check(d['validation'] is None,'extra assay')
        row=dict(d,state=s.tobytes().hex())
        previous=digest(row)
        if folder and b in (0,1,10,100):
            check(digest((folder/str(h)/(str(b)+'.json')).read_bytes())==previous,'local checkpoint')
    check(saved['end']==previous,'final link')
    return dict(h=h,training=dict(train),validation=dict(validcounts),metrics=summaries,
                end=previous,source=saved['source'],base=held[-1]['base'],
                oracle_gain=held[-1]['optimal'],cost=c)


if __name__=='__main__':
    args=sys.argv[1:]
    folder=None
    if args and args[0]=='--checkpoints':
        folder=Path(args[1])
        args=args[2:]
    which=list(map(int,args)) or range(8)
    lib=engine()
    simulate=pc.reader()
    for h in which:
        item=exercise(h,lib,simulate,folder)
        print(pc.canonical(item).decode(),flush=True)
        print('verified',h,file=sys.stderr,flush=True)
