"""Independent retained-state transitions, paid features and terminal choices."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import ctypes as C
import gzip
import json
import os
import numpy as np
if __package__:
    from . import read_pairs as P
    from .read_machine import lower
    from .read_static import losses
    from .read_world import HERE,FIRST,archive,require,sha
else:
    import read_pairs as P
    from read_machine import lower
    from read_static import losses
    from read_world import HERE,FIRST,archive,require,sha

JOINT=('learning','exchange','unweighted','medoid','soft','early','middle','zero','stable')
UNIFORM=('learning','exchange','medoid','stable')
NAMES=tuple('joint-'+m for m in JOINT)+tuple('uniform-'+m for m in UNIFORM)+('identity',)
STEPS=(0,1,10,100)


@lru_cache
def kernel():
    lib=C.CDLL(os.environ['AFTERGLOW_PROOF'])
    lib.readback.argtypes=[C.c_int]+[C.c_void_p]*7
    lib.readback.restype=None
    lib.many.argtypes=[C.c_int]*3+[C.c_void_p]*3
    lib.many.restype=None
    return lib


@lru_cache
def regression(root,folder,h):
    retained=json.loads(gzip.decompress((root/f'retained-{h}.json.gz').read_bytes()))
    require(retained['h']==h and len(retained['receipts'])==101)
    result={}
    for b in STEPS:
        v=json.loads((folder/'survival'/str(h)/f'{b}.json').read_bytes())
        require({k:q for k,q in v.items() if k!='state'}==retained['receipts'][b])
        require((v['h'],v['b'])==(h,b))
        gram=np.frombuffer(bytes.fromhex(v['state']),'<f8').reshape(90,92)
        require(sha(gram.tobytes())==v['stat'] and np.isfinite(gram).all())
        require(np.array_equal(gram[:,:90],gram[:,:90].T))
        system=gram[:,:90]+3*np.eye(90)
        params=np.linalg.solve(system,gram[:,90:])
        require(sha(params.tobytes())==v['parameter'])
        require(np.max(np.abs(system@params-gram[:,90:]))<1.e-6)
        result[b]=params
    return result


def prepare(root,folder,h,s,x,y):
    moves,rows=P.construction(s)
    future=P.synthetic(len(x))
    f,_=P.forecasts(rows,moves,x,y,future)
    params=P.weights(root,folder/'training',h,100)
    preference=P.scores('learned',params,f)
    common=dict(proposals=len(moves),alternatives=len(rows),synthetic=future,
                edits=sha(moves.tobytes()),candidates=sha(rows.tobytes()),
                forecasts=P.seal(f),evaluations=(len(x)+4)*len(rows),parameters=P.seal(params))
    return moves,dict(joint=preference,uniform=np.zeros_like(preference)),common


def recover(parent,moves,events,picks,champions):
    """Use cumulative proposals since the reset. Compare at each best step."""
    n,q=events.shape
    require(n==12 and q==1600 and events.min()>=0 and events.max()<len(moves)*16)
    snapshots=[]
    edits=moves.tolist()
    for path,last,ref in zip(events,picks,champions):
        z=parent.tolist()
        low=int(last)
        require(low==last and 0<=low<=q)
        if low==0:
            require(z==ref.tolist())
        for i,code in enumerate(path.tolist(),1):
            if code%2:
                action,kind=divmod(code,16)
                p,j,k,t=edits[action]
                p=10*p+1
                op=kind//4
                if op!=1:
                    z[p+j],z[p+k]=z[p+k],z[p+j]
                if op!=0:
                    if t<2:
                        z[p+j+5]=1+(z[p+j+5]+t)%3
                    else:
                        olds=[(j+r)%5 for r in range(1,5)]
                        z[81+j]=olds[(olds.index(z[81+j])+t-1)%4]
            if i==low:
                require(z==ref.tolist(),'best-step replay')
            if i%200==0:
                snapshots.append(z.copy())
    return np.asarray(snapshots,dtype='<i4')


def unique(rows):
    present=set()
    out=[]
    for row in rows:
        key=row.tobytes()
        out.append(key not in present)
        present.add(key)
    return np.array(out,dtype=bool)


def walk(s,x,y,moves,advice,shared,reference):
    data=P.array(s)
    require(s[0]>=2 and 0<len(x)<=32 and np.shape(x)==np.shape(y)==(len(x),6))
    u=np.ascontiguousarray(x,dtype='<i4')
    v=np.ascontiguousarray(y,dtype='<f8')
    pref=np.ascontiguousarray(advice,dtype='<f8')
    require(0<=u.min() and u.max()<8192 and np.isfinite(v).all())
    require(pref.shape==(320 if s[0]==2 else 800,) and np.isfinite(pref).all())
    events=np.empty((12,1600),dtype='<i4')
    best=np.empty((12,86),dtype='<i4')
    logs=np.empty((12,5),dtype='<f8')
    kernel().readback(len(x),*(a.ctypes.data for a in (u,v,data,pref,events,best,logs)))
    choice=int(np.argmin(logs[:,0]))
    hashes=[sha(r.tobytes())for r in events]
    info=reference['work']
    evidence=dict(paths=12,length=1600,prior=sha(pref.tobytes()),log=logs.tolist(),
          trace=hashes,selection=choice,unique=int(unique(best).sum()),distinct=int((best!=data).any(1).sum()),
          best=sha(best.tobytes()),sequence=[z for z in events[choice,:int(logs[choice,1])].tolist()if z%2],
          orders=int(logs[:,4].sum()),evaluations=12*1601,proposal=shared)
    require({**evidence,'anchor':info['anchor']}==info,'logged walk')
    fields=recover(data,moves,events,logs[:,1],best)
    order=list(range(12))
    order[0],order[choice]=choice,0
    bank=np.vstack([best[order],fields,data])
    require(bank.shape==(109,86) and P.decode(bank[0])==reference['s'],'first visit')
    return bank,unique(bank),hashes,logs


def inputs(bank,x,y,keep):
    fake=np.random.default_rng([933122,len(x)]).integers(8192,size=(4,6))
    fake[1]=fake[0]
    fake[1,0]^=32
    z=P.rollout(bank,x)
    yn=np.asarray(y).ravel()
    center=z.mean(1)
    dx=z-center[:,None]
    var=(dx*dx).sum(1)
    gain=(dx*(yn-yn.mean())).sum(1)/np.where(var>0,var,1.)
    bias=yn.mean()-center*gain
    future=P.rollout(bank,fake)*gain[:,None]+bias[:,None]
    residual=z*gain[:,None]+bias[:,None]-yn
    cost,_,_=losses(z,yn)
    n=len(yn)+.35
    zx=z.sum(1)
    zz=(z*z).sum(1)-zx*zx/n
    xy=(z*yn).sum(1)-zx*yn.sum()/n
    a=np.clip(np.abs(xy)/np.maximum(zz,1.e-10),.85,1.15)
    energy=(yn*yn).sum()-yn.sum()**2/n+a*(a*zz-2*np.abs(xy))
    require(np.max(abs(cost-energy))<1e-7,'energy')
    d=np.minimum(8.,abs(future[None,:,:]-future[:,None,:])).mean(2)/8
    risks=[]
    for temp in (np.inf,1.28,5.):
        w=np.exp(-(energy-min(energy))/temp)
        w[~keep]=0.
        w/=w.sum()
        risks.append((d*w[None,:]).sum(1))
    paid=energy-energy[0]
    mse=(residual**2).mean(1)
    gap=abs(z-z[0])
    q=np.maximum(1.-np.abs(residual)/8,0.).mean(1)
    changes=bank!=bank[0]
    base=np.column_stack([np.sign(paid)*np.log1p(abs(paid)),np.tanh(paid/4),np.log1p(mse),q,
        abs(residual).max(1)/8,abs(gain),bias/4,gap.mean(1),(gap!=0).mean(1),d[:,0],
        changes[:,1:81].sum(1)/5,changes[:,81:].sum(1)/3,*risks])
    relative=base-base[0]
    factors=[bank[:,0]==3,np.array([np.log1p(mse[0])]),np.array([np.log(keep.sum())]),
             np.minimum(2.,d[:,0]*10),np.exp(-np.maximum(0.,paid)/5.)]
    features=np.hstack([relative]+[relative*factor[:,None]for factor in factors])
    require(features.shape==(109,90) and not np.any(features[0]))
    return features,future,np.stack(risks),energy


def nominate(inputs,models,keep):
    design,_,risk,energy=inputs
    est=design@models[100]
    z=dict(learning=est[:,0],exchange=est[:,1],unweighted=-risk[0],
           medoid=-risk[1],soft=-risk[2])
    for k,stage in [('early',1),('middle',10),('zero',0)]:
        z[k]=(design@models[stage])[:,0]
    out={}
    for m,v in z.items():
        rounded=np.round(v,12)
        out[m]=max(np.flatnonzero(keep).tolist(),key=lambda j:rounded[j])
    out['stable']=108 if energy[-1]<=energy[0]+1.e-7 else 0
    require(out['zero']==0)
    return out


def audit(root,folder,buyer,save=None):
    logs=Counter()
    results=[]
    fields=[]
    raw=[archive(root,stage+'-'+buyer)for stage in ('buy','base','walk','last')]
    for t,b,w,l in zip(*raw,strict=True):
        require(t['sha']==b['sha']==w['sha']==l['sha']==sha([t['x'],t['y']]))
        require(l['audit']=='joint-learning' and set(l['arms'])=={k+z for k in NAMES for z in ('','-cold')})
        h=t['g']-FIRST
        for n,tag in ((16,''),(32,'-cold')):
            init=b['arms']['reheat-minimum'+tag]
            s=init['s']
            x=t['x'][:n]
            y=t['y'][:n]
            key=sha([x,y])
            require(init['prefix']==key and init['raw']==lower(s))
            dynamic=s[0]>=2
            if dynamic:
                moves,advice,shared=prepare(root,folder,h,s,x,y)
                params=regression(root,folder,h)
            for kind,arms in (('joint',JOINT),('uniform',UNIFORM)):
                r=w['arms'][kind+tag]
                require(r['prefix']==key and r['work']['anchor']==init['sha'])
                require(r['raw']==lower(r['s']) and r['sha']==sha(r['raw'].encode()))
                if dynamic:
                    bank,keep,trace,metrics=walk(s,x,y,moves,advice[kind],shared,r)
                    context=inputs(bank,x,y,keep)
                    choices=nominate(context,params,keep)
                    feature,future,risks,cost=context
                    require(abs(cost[0]-min(metrics[:,0]))<1.e-7)
                    require(cost[0]<=cost[-1]+1.e-7)
                    common=dict(trace=sha(trace),bank=sha(bank.tobytes()),unique=int(sum(keep)),
                        retained=sha(keep.tobytes()),features=sha(feature.tobytes()),forecast=sha(future.tobytes()),
                        risks=sha(risks.tobytes()),losses=sha(cost.tobytes()),work=metrics.tolist(),
                        models=P.seal(params))
                    logs['dynamic']+=1
                    logs['steps']+=12*1600
                    logs['orders']+=int(metrics[:,4].sum())
                    logs['distinct']+=int(sum(keep))
                    logs['alternatives']+=int(sum(keep)>1)
                    logs['terminal_duplicate']+=int(not keep[-1])
                else:
                    bank=P.array(s)[None,:]
                    keep=np.array([True])
                    require(r['s']==s and r['work']['evaluations']==0)
                    choices=dict.fromkeys(arms,0)
                    common=dict(unique=1)
                    logs['fixed']+=1
                fields.append(dict(g=t['g'],k=t['k'],n=n,kind=kind,sha=t['sha'],bank=bank.tobytes().hex()))
                for method in arms:
                    arm=l['arms'][kind+'-'+method+tag]
                    j=choices[method]
                    event=dict(common,index=j,anchor=init['sha'],visit=r['sha'])
                    if dynamic:
                        event['score']=float(cost[j])
                        require(keep[j] or method=='stable')
                    require(event==arm['work'],str((buyer,h,t['k'],kind,n,method,
                        [key for key in event if event[key]!=arm['work'].get(key)])))
                    require(arm['s']==(P.decode(bank[j])if dynamic else s))
                    require(arm['prefix']==key and all(arm['cost'][k]>=v for k,v in init['cost'].items()))
                    require(arm['raw']==lower(arm['s']) and arm['sha']==sha(arm['raw'].encode()))
                    logs['decisions']+=1
                    if method=='learning':
                        logs['changed']+=int(j!=0)
                        logs['intermediate']+=int(12<=j<108)
                        if kind=='joint':
                            ident=l['arms']['identity'+tag]
                            require(dict(ident,cost=arm['cost'])==arm)
                            require(all(ident['cost'][k]>=v for k,v in init['cost'].items()))
                            logs['identity']+=1
                    results.append([t['g'],t['k'],n,kind,method,j,arm['sha'],sha(event)])
    if save is not None:
        save.mkdir(parents=True,exist_ok=True)
        (save/(buyer+'.json.gz')).write_bytes(gzip.compress(json.dumps(fields).encode(),mtime=0))
    return dict(stats=logs,digest=sha(results),bank_digest=sha(fields))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--states',type=Path)
    p.add_argument('--banks',type=Path)
    p.add_argument('buyers',nargs='*',default=P.BUYERS)
    args=p.parse_args()
    folder=args.states or args.root.parent/'work/.cache/afterglow'
    print(json.dumps({b:audit(args.root,folder,b,args.banks)for b in args.buyers},sort_keys=True,indent=2))
