"""Conditional survival on the same 808 batches. No new environment calls."""
import gzip,json,sys
import numpy as np
from . import survivors as s,credit as c,train
from .records import require,digest,canonical,path,pack,commit_once,measure,total,CACHE


def practice(h):
    return json.loads(gzip.decompress(path('practice-'+str(h)).read_bytes()))


def batch(h,e):
    b=e['b']
    x=np.frombuffer(bytes.fromhex(e['x']),dtype='<i2').reshape(100,8,6)
    y=np.frombuffer(bytes.fromhex(e['paid']),dtype='<f8').reshape(100,4,6)
    r=np.random.default_rng([673945,h,b])
    r.integers(1024,size=(100,8,6))
    r.integers(5,size=100)
    anchors,start=c.initial(r,x[:,:4],y)
    require(start==e['source'] and digest(anchors.tobytes())==e['anchor'],'initial proposals')
    bank,keep,trace,log=[np.stack(v) for v in zip(*(s.recover(a,w[:4],z) for a,w,z in zip(anchors,x,y)))]
    f=s.describe(bank,keep,x[:,:4],y,x[:,4:])
    require(np.allclose(f[3][:,0],log[:,:,0].min(1),rtol=0.,atol=1e-7),'loss consistency')
    tag=dict(batch=b,tape=e['pre'],visits=digest(bank.tobytes()),trace=digest(trace.tobytes()),
             candidates=int(keep.sum()),orders=int(log[:,:,4].sum()),moves=int(log[:,:,2].sum()),
             scores=digest(f[3].tobytes()),feature=digest(f[0].tobytes()),future=digest(f[1].tobytes()))
    before=digest(canonical(tag))
    reply=np.frombuffer(bytes.fromhex(e['reply']),dtype='<f8').reshape(100,1,24)
    q=c.errors(f[1]-reply).mean(2)
    t=q-q[:,:1]
    swap=t.copy()
    # Scramble the return labels within a customer, keeping the zero reference.
    for i in range(100):
        ids=np.flatnonzero(keep[i])[1:]
        swap[i,ids]=r.permutation(t[i,ids])
    tag.update(pre=before,targets=digest(t.tobytes()),shuffle=digest(swap.tobytes()),
               base=float(q[:,0].mean()),optimal=float(np.where(keep,t,-2.).max(1).mean()))
    return f,keep,t,swap,tag


def fit(stats,group):
    f,keep,t,swap,event=group
    a=f[0][keep]
    targets=np.stack([t[keep],swap[keep]],axis=1)
    return stats+np.column_stack([a.T@a,a.T@targets])


def assess(model,group):
    f,keep,t,_,_=group
    out={}
    for m,ids in s.predict(f,model,keep).items():
        delta=t[np.arange(len(t)),ids]
        out[m]=dict(index=ids.tolist(),return_mean=float(delta.mean()),deltas=delta.tolist())
    return out


def checkpoint(h,b):
    return CACHE/'survival'/str(h)/(str(b)+'.json')


def decode(row):
    stats=np.frombuffer(bytes.fromhex(row['state']),dtype='<f8').reshape(90,92)
    require(digest(stats.tobytes())==row['stat'] and
            digest(s.parameters(stats).tobytes())==row['parameter'],'weights')
    return stats


def load(h,b):
    row=json.loads(checkpoint(h,b).read_bytes())
    require((row['h'],row['b'])==(h,b),'model identity')
    return s.parameters(decode(row))


def step(h,b,stats,valid,source):
    group=batch(h,source['events'][b-1]) if b else None
    a=fit(stats,group) if b else stats
    p=s.parameters(a)
    v=assess(p,valid) if b in train.STOPS else None
    return dict(h=h,b=b,state=a.tobytes().hex(),stat=digest(a.tobytes()),
                parameter=digest(p.tobytes()),event=group[-1] if b else None,validation=v)


def run(h,stop=100):
    name='retained-'+str(h)
    p=path(name)
    old=json.loads(gzip.decompress(p.read_bytes())) if p.exists() else None
    source,reading=measure(practice,h)
    valid,fee=measure(batch,h,source['valid'])
    setup=old['setup'] if old else total(reading,fee)
    stats=np.zeros((90,92))
    prev=digest(canonical(valid[-1]))
    receipts=[]
    for b in range(101):
        f=checkpoint(h,b)
        if not f.exists():
            row,bill=measure(step,h,b,stats,valid,source)
            row.update(parent=prev,cost=old['receipts'][b]['cost'] if old else bill)
            f.parent.mkdir(parents=True,exist_ok=True)
            commit_once(f,canonical(row))
        row=json.loads(f.read_bytes())
        require((row['h'],row['b'],row['parent'])==(h,b,prev),'parent')
        stats=decode(row)
        prev=digest(f.read_bytes())
        receipts.append({k:v for k,v in row.items() if k!='state'})
        if b==stop and b<100:
            return prev
    v=dict(h=h,source=source['end'],valid=valid[-1],end=prev,setup=setup,
           receipts=receipts,cost=total(setup,*[r['cost'] for r in receipts]),new_orders=0)
    if old:
        require(old==v,'retained replay')
    else:
        commit_once(p,pack(v))
    print(h,prev,v['cost']['cpu'],flush=True)
    return prev


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
