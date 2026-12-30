import json,sys,subprocess,time
import numpy as np
from collections import Counter
from .physics import draw,bare,loaded,SETTINGS,grid,LAYOUTS
from circuits.laws import learn
from lab.junction_episode import calibrate,menu,acquire,pooled,emit,digest

def deploy(programs,fit,ask):
    # New interpreter for each refit horizon. The query labels never enter.
    script="""import sys,json,numpy as np
from lab.graph import Program
programs,fit,ask=json.load(sys.stdin)
idx=np.asarray([i for i,y in fit])
y=np.array([y for i,y in fit])
def predict(p):
    v=np.array(Program.load(p).run(list(range(2187))))/1e7
    a,b=np.linalg.lstsq(np.column_stack([v[idx],np.ones(len(y))]),y,rcond=None)[0]
    return [[float(a),float(b)],(a*v[ask]+b).tolist()]
print(json.dumps([predict(p) for p in programs]))"""
    z=subprocess.run([sys.executable,'-B','-c',script],input=json.dumps([programs,fit,ask]),text=True,capture_output=True,check=True)
    return json.loads(z.stdout)

def trial(h,kind,laws):
    G=grid()
    edges,ports=draw(h,'bridge' if kind in ('keep','reverse') else kind)
    base=bare(edges,SETTINGS).round(10).ravel()
    labels=(loaded(edges,ports,G) if kind not in ('keep','reverse') else bare(edges,G[:,:5])[:,0]*(1 if kind=='keep' else -1)).round(10)
    rng=np.random.default_rng(h+1)
    first=[int(j*3+i%3) for i,j in enumerate(rng.permutation(len(SETTINGS))[:8])]
    prefix=[(j,float(base[j])) for j in first]
    paid={'load':set(),'pair':set(first)}
    def meter(what,j,pre):
        assert j==pre['index'] and j not in paid[what]
        paid[what].add(j)
        return float((base if what=='pair' else labels)[j])
    start=time.process_time()
    w=Counter()
    record,options,events=calibrate(SETTINGS,prefix,meter,w)
    out=dict(h=h,kind=kind,pairs=record,experiments=events,work=w,options=len(options))
    if not options or w['censored']:
        out['failure']='support'
        return out
    t=options[0]
    plans,P=menu(t,laws,G,'factor',w)
    fit,events,j=acquire(P,16-len(record),meter,w)
    choice=plans[j]
    out.update(model=t,plan=choice,loads=fit,load_forecasts=events)
    raw,edge=emit(t,choice,laws,G)
    broken,_=emit(t,choice,laws,G,True)
    restored,_=emit(t,choice,laws,G)
    assert restored==raw
    out.update(cpu=time.process_time()-start,edge=edge,changed=broken!=raw)
    rest=list(map(int,rng.permutation(np.setdiff1d(np.arange(len(G)),list(paid['load'])))))
    later=[(j,float(labels[j])) for j in rest[:16]]
    out['later']=later
    ask=rest[16:]
    for n,seen in [(16,fit),(32,fit+later)]:
        z=out[str(n)]={}
        progs=dict(live=raw,cut=broken,restored=restored)
        for name in ['factor','inverse','raw']:
            tic=time.process_time()
            opt,bill=pooled(SETTINGS,record,G,seen,laws,name)
            z[name]=dict(cpu=time.process_time()-tic,work=bill)
            if opt is not None:
                progs[name]=emit(*opt,laws,G)[0]
                z[name].update(model=opt[0],plan=opt[1])
        solutions=deploy(list(progs.values()),seen,ask)
        assert solutions[0]==solutions[2]
        for name,(head,p) in zip(progs,solutions):
            err=abs(p-labels[ask])/abs(labels[ask])
            z.setdefault(name,{}).update(head=head,hash=digest(np.array(p)),within=float(np.mean(err<.01)),worst=float(err.max()))
    return out

if __name__=='__main__':
    laws,_=learn()
    for h in range(int(sys.argv[1]),int(sys.argv[2])):
        for k in [*LAYOUTS,'keep','reverse']:
            print(json.dumps(trial(h,k,laws)),flush=True)
