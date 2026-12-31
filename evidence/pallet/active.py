"""Target the remaining uncertainty of a calibrated bank with balanced walks."""
import numpy as np
from . import buy,search,port
from .records import canonical,digest,require


def menus(i):
    rng=np.random.default_rng([665072,i])
    positions=np.array([[0,1,2,3,4,4],[0,2,4,3,2,1],[0,1,2,2,3,4],
                        [0,2,4,2,0,1],[0,0,1,1,2,2],[0,1,1,2,2,3]])
    ids=rng.integers(1,12,size=(512,6))
    p=positions[rng.integers(len(positions),size=len(ids))]
    # A few entirely free choices and virgin gauge contacts differentiate twins.
    ids[:128]=rng.integers(12,size=(128,6))
    p[:64]=rng.integers(5,size=(64,6))
    return 10*ids+2*p+rng.integers(2,size=ids.shape)


def decide(x,y):
    u,v,base,z=search.start(x,y)
    options=menus(len(x))
    log={}
    if z['direct']:
        a=base[None]
    else:
        a,m,hits,gap,w=search.pool(u,v,16,10)
        a=np.unique(a[hits==hits.max()],axis=0)
        log=dict(visits=digest(canonical(w)),tests=sum(r['intervals'] for r in w),
                 terms=sum(r['terms']for r in w),edits=sum(r['edits']for r in w),
                 top=int(hits.max()),modes=[m.count(i)for i in (1,2,3)])
    val=search.simulate(a,options).astype(int)
    # Each equal prediction gives one ordered agreeing pair per pair of models.
    ix=val.reshape(len(a),-1)+36*np.arange(options.size)
    hist=np.bincount(ix.ravel(),minlength=36*options.size).reshape(*options.shape,36)
    gain=6*len(a)**2-(hist**2).sum((1,2))
    j=int(gain.argmax())
    forecast=(hist[j].argmax(1)+z['offset']).tolist()
    event=dict(log,count=len(a),index=j,forecast=forecast,disagreements=int(gain[j]),
               menu=digest(options.tobytes()),proposals=digest(a.tobytes()),
               logits=digest(gain.tobytes()),replies=digest(val[:,j].tobytes()))
    return options[j].tolist(),event


def buyer(ask):
    x,y,events=[],[],[]
    for w in port.OPEN+buy.edges():
        events.append(buy.forecast(w,y[0][0]-4 if y else 0))
        y.append(ask(w.copy()))
        x.append(w.copy())
    while len(x)<32:
        w,h=decide(x,y)
        h['before']=digest(canonical([x,y,w]))
        events.append(h)
        y.append(ask(w.copy()))
        x.append(w)
    return dict(x=x,y=y,events=events)
