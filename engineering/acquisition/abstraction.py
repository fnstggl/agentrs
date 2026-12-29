"""Can examples teach which inputs mean the same thing under NEW readouts?
A model starts with one state per input cell. Merge only when prior experiments
support a shared cause after marginalizing over the unknown input bindings.
"""
import numpy as np
from binding import Agent, CLASSES, CELLS, NOISE, N, fit, address, FORWARD, REVERSE
from binding_run import sample
from study import scores
from pathlib import Path
import time,sys,json

def lse(x):
    m=x.max(-1)
    return m+np.log(np.exp(x-m[...,None]).sum(-1))

def discover(x,y):
    b,n=y.shape
    cells=address(x).transpose(0,2,1)
    idx=((np.arange(b*N).reshape(b,N,1)*CELLS+cells)*CLASSES+y[:,None])
    counts=np.bincount(idx.flatten(),minlength=b*N*CELLS*CLASSES).reshape(b,N,CELLS,CLASSES)
    ratio=np.log((1-NOISE+NOISE/CLASSES)/(NOISE/CLASSES))
    likelihood=lambda z:lse(ratio*z)-np.log(CLASSES)
    # Terms common to all partitions (e.g. n*log(noise/4)) cancel.
    part=np.arange(CELLS)
    seq=[]
    while counts.shape[2]>1:
        l=likelihood(counts)
        scores0=l.sum(2)
        k=counts.shape[2]
        lo,hi=np.triu_indices(k,1)
        scores=[]
        for i in range(0,len(lo),48):
            u=lo[i:i+48]; v=hi[i:i+48]
            delta=likelihood(counts[:,:,u]+counts[:,:,v])-l[:,:,u]-l[:,:,v]
            scores.append(lse((scores0[:,:,None]+delta).transpose(0,2,1)).sum(0))
        sc=np.concatenate(scores)-lse(scores0).sum()
        best=sc.argmax()
        if sc[best]<=np.log(len(lo))+1: break
        a,z=lo[best],hi[best]
        seq.append((int(a),int(z),float(sc[best])))
        counts[:,:,a]+=counts[:,:,z]
        counts=np.delete(counts,z,axis=2)
        part[part==z]=a
        part[part>z]-=1
    return part,seq

def patterns(rng,n):
    # Restrict to distinct partitions of eight causes even up to relabelling.
    # No assignment or cause count appears in the agent.
    seen=set()
    out=[]
    while len(out)<n:
        f=rng.integers(4,size=8)
        if len(set(f))<3: continue
        k=(f[:,None]==f).tobytes()
        if k in seen: continue
        seen.add(k);out.append(f)
    return np.stack(out)

def host(seed,n):
    r=np.random.default_rng(seed)
    order=r.permutation(len(FORWARD))
    allowed=lambda v:np.r_[FORWARD[v],REVERSE[v]]
    classes=patterns(r,64+n)
    latent=r.permutation(np.arange(CELLS)%8)
    different=r.permutation(latent)
    train=sample(r,64,allowed(order[:18]),classes[:64,latent],32)
    recipient=sample(r,n,allowed(order[18:]),classes[64:,latent],80)
    other=sample(r,n,allowed(order[18:]),classes[64:,different],80,x=recipient[0])
    return train[:2],recipient,other,latent

def grouping_loss(x,y,part,blend=False,template=None):
    # All predictors receive exactly the first 32 rows in random order.
    a=Agent(x,template)
    a.cells=part[a.cells]
    b=Agent(x) if blend else None
    w=.5 if blend else 1.
    q=np.arange(32,len(x))
    for i in range(33):
        if i in (0,1,2,4,8,16,32):
            p=a.forecast(q)
            if blend: p=w*p+(1-w)*b.forecast(q)
            yield p,w
        if i==32: break
        if blend:
            p=w*a.forecast([i])[0,y[i]]
            w=p/(p+(1-w)*b.forecast([i])[0,y[i]])
            b.see(i,int(y[i]))
        a.see(i,int(y[i]))

def run(seed,n=32):
    start=time.process_time()
    (x,y),test,outside,truth=host(seed,n)
    models={'scratch':np.arange(CELLS),'oracle':truth}
    result=dict(seed=seed,n=n,training={},sets={})
    result['true_groups_for_audit']=truth.tolist()
    for t in (4,16,64,'shuffled'):
        u=time.process_time()
        a,b=(x[:t],y[:t]) if t!='shuffled' else (x,np.random.default_rng(seed+916).permuted(y,axis=1))
        part,seq=discover(a,b)
        result['training'][str(t)]=dict(cells=int(part.max()+1),cpu=time.process_time()-u,groups_for_audit=part.tolist())
        models[str(t)]=part
    models['permuted']=np.random.default_rng(seed+412).permutation(models['64'])
    models['hedge']=models['64']
    u=time.process_time()
    table,_=fit(x,y,seed+123)
    models['template']=np.arange(CELLS)
    result['training']['template']=dict(cpu=time.process_time()-u)
    result['cpu_fit']=time.process_time()-start
    for name,(X,Y,_) in [('new_readout',test),('new_partition',outside)]:
        z=result['sets'][name]={}
        for k,p in models.items():
            u=time.process_time()
            data=[[[*scores(f,v[32:]),w] for f,w in grouping_loss(s,v[:32],p,k=='hedge',table if k=='template' else None)] for s,v in zip(X,Y)]
            l,acc,w=np.mean(data,0).T
            z[k]=dict(nll=l.round(7).tolist(),accuracy=acc.round(7).tolist(),trust=w.round(7).tolist(),cpu=time.process_time()-u)
        print(name,{k:round(v['nll'][-2],4) for k,v in z.items()},time.process_time()-start,flush=True)
    result['cpu']=time.process_time()-start
    return result

if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(int(sys.argv[1])))+'\n')
