"""Direct paired return and absolute return fits from the same smaller installations."""
from pathlib import Path
import sys,json
import numpy as np
from . import judgment as j,practice_port as practice,port
from .records import (CACHE,canonical,commit_once,digest,measure,pack,path,require,total)

STOPS=(0,1,10,100)
N=100
MODES=('paired','value','shuffle')


def design(h,b,n=N):
    r=np.random.default_rng([45374,h,b])
    schedule=r.integers(3,size=n)
    x=r.integers(256,size=(n,32,4))
    x[:,:2]=port.OPEN
    g=np.arange(64)
    cover=2*(g%8+16*(g//8))+r.integers(2,size=(n,64))+16*r.integers(2,size=(n,64))
    ids=r.random((n,64)).argsort(1)
    grid=np.take_along_axis(cover,ids[:,:56],axis=1).reshape(n,14,4)
    x[schedule==1,2:16]=grid[schedule==1]
    # Eight local and eight independent four-sample assessment orders.
    pos=r.integers(16,size=(n,22,2))
    steps=r.integers(-3,4,size=(3,n,22,2))
    for t in range(4):
        if t:
            pos=np.clip(pos+steps[t-1],0,15)
        q=pos[:,:,0]+16*pos[:,:,1]
        x[schedule==2,2:16,t]=q[schedule==2,:14]
        x[:,24:,t]=q[:,14:]
    shuffle=r.random((n,64)).argsort(1)
    return x[:,:16],x[:,16:],shuffle


def batch(h,b,n=N):
    ask=practice.meters(h,b,n)
    x,u,shuffle=design(h,b,n)
    y=ask(x)
    rows=[j.proposals(a.tolist(),v.tolist(),f,True)for a,v,f in zip(x,y,u,strict=True)]
    banks,z,p,s,logs=zip(*rows)
    f,orientation,weight=j.features(x,y,u,np.stack(p),np.asarray(s))
    tag=dict(b=b,n=n,x=np.concatenate([x,u],1).astype('u1').tobytes().hex(),
             first=np.packbits(y).tobytes().hex(),
             work=digest(canonical(logs)),sizes=[len(a) for a in banks],
             proposals=sum(a['cases']for a in logs),sites=sum(a['sites']for a in logs),
             visits=sum(a['ticks']for a in logs),
             accepted=sum(a['accepted']for a in logs),features=digest(f.tobytes()),
             forecast=digest(np.stack(p).tobytes()),orientation=digest(orientation.tobytes()),
             mass=digest(weight.tobytes()),shuffle=digest(shuffle.tobytes()))
    tag['sealed']=digest(canonical(tag))
    outcome=ask(u)
    tag.update(later=np.packbits(outcome).tobytes().hex(),
               orders=32*n,moves=448*n,replies=128*n)
    return dict(f=f,orientation=orientation,p=weight,outcome=outcome,
                shuffle=shuffle,z=z,tag=tag)


def apply(stats,v):
    return j.update(stats,*(v[k]for k in ('f','orientation','p','outcome','shuffle')))


def assess(weights,v):
    y=v['outcome'].reshape(len(v['f']),-1)
    p=j.predict(v['f'],v['orientation'],weights)
    rows=[]
    for z,w,u in zip(v['z'],p,y,strict=True):
        ids,scores=j.rank(z,w)
        accuracy=(z==u).mean(1)
        rows.append(dict(ids=ids.tolist(),score=accuracy[ids].tolist(),first=float(accuracy[0]),
                         best=float(accuracy.max()),utilities=digest(scores.tobytes())))
    return dict(rows=rows,mean=np.mean([r['score']for r in rows],axis=0).tolist(),
                first=float(np.mean([r['first']for r in rows])),
                best=float(np.mean([r['best']for r in rows])))


def checkpoint(h,b):
    return CACHE/'practice'/str(h)/(str(b)+'.json')


def decode(row):
    v=bytes.fromhex(row['state'])
    a=np.frombuffer(v,dtype='<f8').reshape(j.initial().shape)
    require(row['stat']==digest(v) and row['model']==digest(j.model(a).tobytes()),'integrity')
    return a


def load(h,b=100):
    require(b in STOPS,'checkpoint')
    row=json.loads(checkpoint(h,b).read_bytes())
    require((row['h'],row['b'])==(h,b),'identity')
    return j.model(decode(row))


def step(h,b,stats,valid):
    episode=batch(h,b) if b else None
    a=apply(stats,episode) if b else stats
    weights=j.model(a)
    holdout=assess(weights,valid) if b in STOPS else None
    buf=a.astype('<f8').tobytes()
    return dict(h=h,b=b,event=episode['tag']if b else valid['tag'],
                model=digest(weights.tobytes()),stat=digest(buf),state=buf.hex(),
                validation=holdout)


def resume_validation(h):
    # Regenerate deterministic inputs on resume, substituting the stored replies.
    z=json.loads(checkpoint(h,0).read_bytes())
    event=z['event']
    from unittest.mock import patch
    replies=iter(np.unpackbits(np.frombuffer(bytes.fromhex(event[key]),dtype='u1')).reshape(N,16,4)
                 for key in ('first','later'))
    with patch.object(practice,'meters',lambda *args:lambda x:next(replies)):
        v=batch(h,0)
    require(v['tag']==event,'validation replay')
    return v


def run(h,stop=100):
    require(0<=h<8 and 0<=stop<=100,'history')
    file=path('practice-'+str(h))
    if file.exists():
        return
    receipts=[]
    parent=digest(canonical(['snap',h]))
    stats=j.initial()
    p=checkpoint(h,0)
    if p.exists():
        v,fee=measure(resume_validation,h)
        p=p.parent
        record=p/f"replay-{len(list(p.glob('replay-*.json')))}.json"
        commit_once(record,canonical(fee))
    else:
        v,initial=measure(batch,h,0)
    for b in range(stop+1):
        p=checkpoint(h,b)
        if not p.exists():
            row,c=measure(step,h,b,stats,v)
            row.update(cost=total(c,initial) if not b else c,parent=parent)
            p.parent.mkdir(parents=True,exist_ok=True)
            commit_once(p,canonical(row))
        row=json.loads(p.read_bytes())
        require((h,b,parent)==(row['h'],row['b'],row['parent']),'chain')
        stats=decode(row)
        parent=digest(p.read_bytes())
        receipts.append({k:v for k,v in row.items() if k!='state'})
        if b%20==0:
            print('practice',h,b,round(sum(u['cost']['cpu']for u in receipts),3),flush=True)
    if stop<100:
        return
    replay=[json.loads(z.read_bytes())for z in sorted(p.parent.glob('replay-*.json'))]
    final=dict(h=h,receipts=receipts,end=parent,extra=replay,
               cost=total(*[u['cost']for u in receipts],*replay))
    commit_once(file,pack(final))


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
