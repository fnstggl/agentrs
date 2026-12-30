"""One episode with common generated offers, selected graph and fresh head."""
import json,sys,time,resource
from copy import copy
import numpy as np
from .filter_editor import build,refit
from .filter_buyer import setup,opening,sequence,training
from .filter_host import device,charset,KINDS
from .graph import check
from .contrast_panel import run

MODES=('learn','split','field','blind','batch','random')
def cold(x,y,G,prior,allowed=None):
    ok=np.ones((len(G),len(x)),bool)
    for j in range(x.shape[1]):
        ok&=G[:,j,None]<=2-x[:,j]
    loss=(ok!=(y==y[0])).sum(1)
    if allowed is not None:
        loss[~allowed]=len(y)+1
    # Use the same prior for ties, independent reconstruction of mistakes.
    log=np.log(prior)[G].sum(1)
    return G[np.where(loss==loss.min(),log,-np.inf).argmax()]

def play(seed,idx,k,model,ntest=32):
    root=seed*101+idx
    base,ask,tests=device(charset(seed),root,k)
    group=np.array(model['group'],bool)
    prior=np.array(model['prior'])
    b=setup(root+9133267,base,group,prior)
    opening(b,ask)
    # Exclude even unqueried offers from grading.
    files=tests(ntest,b.words)
    raw={}
    rows={}
    traces={}
    def fit(n,name,g,x,y,R=group):
        head=refit(g,x,y)
        p=build(g,base,R,head)
        raw[n,name]=p.dump()
        rows.setdefault(n,{})[name]=dict(g=g.tolist(),head=head,ops=len(p.ops),size=len(p.dump()))
    for mode in MODES:
        active=copy(b)
        active.used,active.answers,active.level=b.used[:],b.answers[:],b.level.copy()
        time0=time.process_time()
        events=sequence(active,ask,model,mode)
        seconds=time.process_time()-time0
        g=b.G[active.choose()]
        traces[mode]=dict(events=events,cpu=seconds)
        new=[j for j in range(8,len(b.words)) if j not in active.used][:16]
        for j in new:
            active.hear(j,ask(b.words[j]))
        traces[mode].update(replies=active.answers,paid=active.used)
        for n in (16,32):
            x=b.moves[active.used[:n]]
            y=np.array(active.answers[:n])
            fit(n,mode,g,x,y)
            if mode!='learn':
                continue
            start=time.process_time()
            c=cold(x,y,b.G,prior)
            traces[mode]['cold_cpu'+str(n)]=time.process_time()-start
            fit(n,'restart',c,x,y)
            if n==16:
                check((g==c).all())
            # Frozen homogeneous library. Can represent either sort of practice rule.
            pure=(b.G!=1).all(1)|(b.G!=2).all(1)
            fit(n,'library',cold(x,y,b.G,prior,pure),x,y)
            # Remove access to the acquired relation. Even the buyer's labels are shared.
            singleton=np.eye(8,dtype=bool)
            xx=2*(x>0).astype(np.int8)
            fit(n,'literal',cold(xx,y,b.G,prior,(b.G!=1).all(1)),xx,y,singleton)
            # Erase the first dependency using the induced relation, then refit.
            z=g.copy()
            if (z==1).any():
                z[np.flatnonzero(z==1)[0]]=0
            fit(n,'cut',z,x,y)
            fit(n,'restore',g.copy(),x,y)
            check(raw[n,'learn']==raw[n,'restore'])
    unique=list(dict.fromkeys(raw.values()))
    predictions=dict(zip(unique,run(unique,files),strict=True))
    labels=list(map(ask,files))
    for (n,name),src in raw.items():
        hit=np.array(predictions[src])==labels
        rows[n][name].update(correct=int(hit.sum()),pos=int(hit[:ntest].sum()))
    return dict(k=k,j=idx,base=base,traces=traces,rows=rows,unique=len(unique))

def panel(seed,n=48,reps=2,ntest=32):
    start=time.monotonic()
    model=training(seed,n)
    records=[play(seed,j,k,model,ntest) for j in range(reps) for k in KINDS]
    stats=resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(seed=seed,model=model,ntest=ntest,records=records,
        parent=time.process_time(),child=stats.ru_utime+stats.ru_stime,elapsed=time.monotonic()-start)

if __name__=='__main__':
    z=panel(int(sys.argv[1]),*map(int,sys.argv[3:]))
    with open(sys.argv[2],'x') as f:
        print(json.dumps(z,separators=(',',':')),file=f)
