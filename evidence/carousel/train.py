"""Portable public receipts and local cumulative least-squares statistics."""
import gzip,json,sys
import numpy as np
from . import credit as c,experience
from .records import require,digest,canonical,path,pack,commit_once,measure,total,CACHE

STOPS=(0,1,10,100)


def seal(v):
    return digest(canonical({k:t.tobytes().hex() for k,t in v.items()}))


def batch(h,b):
    x,get=experience.start(h,b)
    paid=get(16)
    anchors,links,base=c.initial(h,b,x[:,:16],paid)
    f,rot,a=c.proposal(anchors,links,x[:,:16],paid)
    future=(c.simulate(anchors,links,x[:,16:])+rot[:,:,None])%7
    # The next eight predictions, fit inputs and candidate set precede feedback.
    log=dict(b=b,x=x.tobytes().hex(),paid=paid.tobytes().hex(),starts=base,
             anchors=digest(anchors.tobytes()),links=digest(links.tobytes()),
             feature=digest(f.tobytes()),shift=digest(rot.tobytes()),
             prefix=digest(a.tobytes()),forecast=digest(future.tobytes()))
    tag=digest(canonical(log))
    y=get(24)
    t=c.targets(future,y)
    s=c.targets(future,np.roll(y,-1,axis=0))
    log.update(pre=tag,reply=y.tobytes().hex(),credit=digest(t.tobytes()),swap=digest(s.tobytes()))
    return (f,t,s,links),log


def update(h,b,state):
    (f,t,s,_),e=batch(h,b)
    state=c.accumulate(state,f,t,s)
    e.update(stat=seal(state),parameter=seal(c.coefficients(state)))
    return e,state


def assess(params,valid):
    f,t,s,links=valid
    rows={}
    for m,gain in c.estimates(params,f,links).items():
        chosen=c.choose(gain)
        reward=t[np.arange(len(t)),chosen]
        rows[m]=dict(loss=float(((gain-t[:,31:])**2).mean()),gain=float(reward.mean()),
                     count=int((chosen>0).sum()),chosen=chosen.tolist(),hits=(reward*8).astype(int).tolist())
    return dict(rows=rows,zero=float((t[:,31:]**2).mean()),
                ceiling=float(np.maximum(0,t[:,31:].max(1)).mean()))


def empty():
    return {k:np.zeros((39,41))for k in ('joint','single')}


def savepoint(h,b):
    return CACHE/'training'/str(h)/(str(b)+'.json')


def decode(row):
    a={k:np.frombuffer(bytes.fromhex(v),dtype='<f8').reshape(39,41) for k,v in row['state'].items()}
    require(set(a)=={'joint','single'} and seal(a)==row['stat'],'checkpoint')
    return a


def load(h,b):
    d=json.loads(savepoint(h,b).read_bytes())
    require((d['h'],d['b'])==(h,b),'practice identity')
    params=c.coefficients(decode(d))
    require(seal(params)==d['parameter'],'trained prior')
    return params


def chunk(h,b,state,valid):
    e,state=update(h,b-1,state) if b else ({},empty())
    score=assess(c.coefficients(state),valid) if b in STOPS else {}
    return dict(h=h,b=b,state={k:t.tobytes().hex() for k,t in state.items()},
                stat=seal(state),parameter=seal(c.coefficients(state)),event=e,validation=score)


def run(h,stop=100):
    require(0<=h<8,'history')
    p=path('practice-'+str(h))
    original=json.loads(gzip.decompress(p.read_bytes())) if p.exists() else None
    (valid,ve),setup=measure(batch,h,100)
    if original:
        require(ve==original['valid'],'validation tape')
        setup=original['setup']
    parent=digest(canonical(ve))
    state=empty()
    bills=[]
    events=[]
    validation={}
    params={}
    for b in range(101):
        f=savepoint(h,b)
        if not f.exists():
            d,cost=measure(chunk,h,b,state,valid)
            # Existing public receipts identify the original bill for replay.
            d.update(parent=parent,bill=original['bills'][b] if original else cost)
            f.parent.mkdir(parents=True,exist_ok=True)
            commit_once(f,canonical(d))
        d=json.loads(f.read_bytes())
        require((d['h'],d['b'],d['parent'])==(h,b,parent),'order')
        state=decode(d)
        require(seal(c.coefficients(state))==d['parameter'],'parameters')
        if b:
            events.append(d['event'])
        if b in STOPS:
            validation[str(b)]=d['validation']
            params[str(b)]=d['parameter']
        bills.append(d['bill'])
        parent=digest(f.read_bytes())
        if b==stop and b<100:
            return parent
    out=dict(h=h,valid=ve,setup=setup,bills=bills,events=events,validation=validation,params=params,
             cost=total(setup,*bills),orders=101*2400,moves=101*19200,end=parent)
    if original:
        require(original==out,'rebuild')
    else:
        commit_once(p,pack(out))
    print(h,parent,out['cost']['cpu'],flush=True)
    return parent


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
