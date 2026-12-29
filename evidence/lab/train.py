"""Development PPO. NumPy only. From evidence run python -m lab.train 101 /tmp/models"""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .adapter import batch
from .core import update,backward,zero
from .heads import model,act,actor_backward,predict,learn_predictions
from .rollout import collect,panel
from .cost import Meter,reconcile
from .split import Manifest
from .schema import require


class Adam:
    def __init__(self,w):
        self.n=0
        self.m={k:np.zeros_like(x) for k,x in w.items()}
        self.v={k:np.zeros_like(x) for k,x in w.items()}

    def apply(self,w,g,lr=.0003):
        norm=np.sqrt(sum(float((z*z).sum()) for z in g.values()))
        require(np.isfinite(norm))
        self.n+=1
        for k,v in w.items():
            d=g[k]/max(norm,1.)
            self.m[k]=.9*self.m[k]+.1*d
            self.v[k]=.999*self.v[k]+.001*d*d
            v-=lr*(self.m[k]/(1-.9**self.n))/(np.sqrt(self.v[k]/(1-.999**self.n))+1e-8)


def optimize(w,opt,trace,meter,shuffler,aux=0.):
    n=len(trace.quality)
    returns=trace.quality.copy()
    if shuffler is not None:
        # Shuffle the entire net reward across episodes. No auxiliary
        # labels may restore the broken reward connection.
        require(aux==0.)
        returns=shuffler.permutation(returns-trace.price/1000)
    goals=[]
    for _,_,_,_,_,fees,_ in reversed(trace.frames):
        if shuffler is None:
            returns=returns-fees
        goals.insert(0,returns.astype(np.float32))
    mask=np.stack([z[4] for z in trace.frames])
    for epoch in range(4):
        records=[]
        h=zero(n)
        for inputs,last,a,old,alive,fees,y in trace.frames:
            h,z,ctx=update(w,h,inputs,last)
            p,v,cache=act(w,h,z,inputs[-1])
            records.append((h,z,p,v,cache,ctx))
        if epoch==0:
            adv=np.stack(goals)-np.stack([rec[3] for rec in records])
            adv=(adv-adv[mask].mean())/(adv[mask].std()+1e-7)
        dh=zero(n)
        g={k:np.zeros_like(x) for k,x in w.items()}
        for i in reversed(range(len(records))):
            inputs,last,a,old,alive,fees,y=trace.frames[i]
            h,z,p,v,cache,ctx=records[i]
            ratio=(p*a).sum(1)/(old*a).sum(1).clip(1e-12)
            clipped=((adv[i]>0)&(ratio>1.2))|((adv[i]<0)&(ratio<.8))
            wt=alive.astype(np.float32)/np.float32(mask.sum())
            ds=(p-a)*(wt*ratio*adv[i]*(~clipped))[:,None]
            lp=np.log(np.maximum(p,1e-15))
            ds+=.01*wt[:,None]*p*(lp-(p*lp).sum(1,keepdims=True))
            dv=.5*wt*(v-goals[i])
            dh0,dz=actor_backward(w,g,cache,ds,dv)
            if aux:
                yh,c=predict(w,h,z)
                df=(yh-y[:,None,None,:])*a[:,:,None,None]*wt[:,None,None,None]*(aux/12)
                da,db=learn_predictions(w,g,c,df)
                dh0+=da
                dz+=db
            dh=backward(w,g,ctx,dh+dh0,dz)
        opt.apply(w,g)
        meter.add('training',updates=1,calls=n*len(records))


def snapshot(w,save,seed,k,shuffled):
    fingerprint=sha256()
    for name,value in sorted(w.items()):
        fingerprint.update(name.encode())
        fingerprint.update(value.tobytes())
    if save is not None:
        save.mkdir(parents=True,exist_ok=True)
        path=save/f'policy_{seed}_{int(shuffled)}_{k}.npz'
        np.savez(path,**w)
        with np.load(path,allow_pickle=False) as copy:
            require(all(np.array_equal(copy[j],x) for j,x in w.items()))
    return fingerprint.hexdigest()


def report(t):
    return dict(quality=float(t.quality.mean()),net=float((t.quality-t.price/1000).mean()),
                price=float(t.price.mean()),presses=t.presses,readings=sum(t.samples),
                first_press=sum(a[0]==0 for a in t.first),
                solved=np.packbits(t.quality.astype('uint8')).tobytes().hex())


def recurrent(seed,shuffled=False,save=None,limits=(0,100,1000,10000),size=128):
    require(0<=seed<10000 and limits[0]==0 and limits[-1]<=10000)
    train=Meter()
    # This entire source is development material. Fresh seeds are within-source.
    start=seed*10000
    test=200000000+seed*2000
    require(size<2000 and start+limits[-1]<=test)
    impl=(Path(__file__).parent/'worlds'/'pairs.py').read_text()
    ws=panel(test,size,2)
    Manifest.check([Manifest.make('console','dev',impl,bytes(ws[0].w.movement),
                                  bytes(ws[0].w.rows),test)])
    w=model(seed)
    rng=np.random.default_rng(seed+3209)
    shuffler=np.random.default_rng(seed+901) if shuffled else None
    opt=Adam(w)
    snapshots=[]
    k=count=0
    train.tick('design')
    audit=Meter()
    random=report(collect(w,ws,audit,np.random.default_rng(seed+821),True,'verification',False))
    audit.tick('verification')
    for limit in limits:
        train.start=Meter().start
        while k<limit:
            n=min(32,limit-k)
            t=collect(w,panel(start+k,n,2),train,rng,keep=False)
            count+=t.presses
            optimize(w,opt,t,train,shuffler)
            k+=n
        train.add('training',stored=sum(x.nbytes for x in w.values()))
        digest=snapshot(w,save,seed,k,shuffled)
        train.tick('training')
        audit.start=Meter().start
        out=report(collect(w,ws,audit,phase='verification',keep=False))
        audit.tick('verification')
        snapshots.append(dict(k=k,hash=digest,**out))
    reconcile(train.rows,train.bill())
    return dict(seed=seed,shuffled=shuffled,size=size,random=random,snapshots=snapshots,
                train=asdict(train.bill()),verification=asdict(audit.bill()),presses=count)


if __name__=='__main__':
    import sys
    for flag in (False,True):
        print(json.dumps(recurrent(int(sys.argv[1]),flag,Path(sys.argv[2])),
                         separators=(',',':')),flush=True)
