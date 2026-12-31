"""Stepwise local investigations. Archive the seed path and paid data."""
import gzip,json,sys
import numpy as np
from . import credit as c,practice_port,port
from .records import require,digest,canonical,path,pack,commit_once,measure,total,CACHE

STOPS=(0,1,10,100)
WIDTH={'joint':119,'single':37}


def seal(v):
    return digest(canonical({k:t.tobytes().hex() for k,t in v.items()}))


def batch(h,b):
    r=np.random.default_rng([673945,h,b])
    count=100
    x=r.integers(1024,size=(count,8,6))
    x[:,:2]=port.OPEN
    # Two different drives lead to the same immediate literal readout
    # from the next command onward. Include a common third command.
    x[:,5]=x[:,4]
    x[:,5,0]^=32<<r.integers(5,size=count)
    buy=practice_port.open_meters(h,b,count)
    y=buy(x[:,:4])
    starts,source=c.initial(r,x[:,:4],y)
    ids=r.integers(20,size=(count,24))
    lengths=np.where(starts[:,0,None]==2,2,5)
    moves=c.EDITS[5*ids+r.integers(lengths,size=ids.shape)]
    actions=np.concatenate([np.zeros((*ids.shape,1),int),moves],axis=2)
    block=c.compose(starts,actions)
    f=c.describe(block,actions,x[:,:4],y,x[:,4:])
    log=dict(b=b,x=x.astype('<i2').tobytes().hex(),paid=y.tobytes().hex(),source=source,
             anchor=digest(starts.tobytes()),edits=digest(actions.tobytes()),
             graphs=digest(block.tobytes()),features=seal(f),forecast=digest(f['later'].tobytes()))
    tag=digest(canonical(log))
    later=buy(x[:,4:])
    base,t=c.targets(f['later'],later)
    _,swap=c.targets(f['later'],np.roll(later,-1,axis=0))
    log.update(pre=tag,reply=later.tobytes().hex(),credit=digest(np.stack(t).tobytes()),
               swap=digest(np.stack(swap).tobytes()),base=float(base.mean()),
               interaction=float(np.mean(np.abs(t[2]-t[0]-t[1]))))
    return (f,t,swap,base),log


def update(h,b,state):
    (f,t,s,_),e=batch(h,b)
    state=c.accumulate(state,f,t,s)
    e.update(stat=seal(state),parameter=seal(c.coefficients(state)))
    return e,state


def assess(params,valid):
    f,t,s,base=valid
    rows={}
    for m,gain in c.estimates(params,f).items():
        chosen=c.choose(gain)
        reward=np.column_stack([np.zeros(len(t[2])),t[2]])[np.arange(len(chosen)),chosen]
        rows[m]=dict(loss=float(((gain-t[2])**2).mean()),gain=float(reward.mean()),
                     count=int((chosen>0).sum()),chosen=chosen.tolist(),returns=reward.tolist())
    return dict(rows=rows,zero=float((t[2]**2).mean()),base=float(base.mean()),
                ceiling=float(np.maximum(0,t[2].max(1)).mean()))


def empty():
    return {k:np.zeros((n,n+2)) for k,n in WIDTH.items()}


def savepoint(h,b):
    return CACHE/'training'/str(h)/(str(b)+'.json')


def decode(row):
    a={k:np.frombuffer(bytes.fromhex(v),dtype='<f8').reshape(WIDTH[k],WIDTH[k]+2) for k,v in row['state'].items()}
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
             cost=total(setup,*bills),orders=101*800,moves=101*11200,end=parent)
    if original:
        require(original==out,'rebuild')
    else:
        commit_once(p,pack(out))
    print(h,parent,out['cost']['cpu'],flush=True)
    return parent


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
