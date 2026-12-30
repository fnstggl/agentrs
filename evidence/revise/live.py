"""End-to-end repair regression. Development only. No code path awards G2."""
import json,sys,time
from . import host,freecold
from .calibrate import retrain,select
from .challenge import eight
from .discovery import train
from .relations import train_relation
from .reuse import donate,alarm,score
from .program import compile_graph
from .falsify import incompatible
from .transfer import ast
from .reuse import Archive

def decide(X,ids,y,t,interface,base,gate,active):
    a=Archive(t,interface)
    for i,b in zip(ids,y):
        a.hear(X[i],b)
    proposal,_,f=a.result(X,ids,y,base)
    choice,p=select(f.tolist(),len(y),active,gate)
    # The port is noiseless. No credit to the network for this veto.
    return (proposal if choice=='accept' and f[2]==0 else base),p,int(f[2])

def recipient(X,read,first,donor,perm,gate,active):
    ids,y,base,w,features,log=eight(X,read,first,donor,perm,active)
    def use(d):
        return decide(X,ids,y,d,perm,base,gate,active)
    winner,p,err=use(donor)
    bad=incompatible(donor)
    restore=use(ast(json.loads(json.dumps(donor))))[0]
    if restore!=winner:raise ValueError('restore')
    trees=dict(live=winner,fresh=base,always=w,wrong=use(donor if bad is None else bad)[0],restored=restore,
               consistent=base if err else w)
    return dict(ids=ids,y=y,trees=trees,probes=log,gate=p,errors=err,mutant=bad)

def regression(m,r,g):
    for seed in range(300,332):
        for source in host.GROUPS['structural']:
            X,Y,first=host.episode(source,seed)
            ds,di,dy=donate(X,first,alarm(Y),m,r)
            for k in host.KINDS:
                X,Y,first=host.episode(k,seed,recipient='fresh')
                for active in (True,False):
                    for cap,donor in ds.items():
                        entry=recipient(X,alarm(Y),first,donor,host.permutation(seed),g,active)
                        entry.update(seed=seed,source=source,target=k,active=active,donor_cap=cap,
                              donor_ids=di[:cap],donor_y=dy[:cap],donor=donor,units=96)
                        entry['scores']=score(X,Y,entry['ids'],entry['y'],entry['trees'])
                        yield entry

if __name__=='__main__':
    start=time.monotonic()
    model,m=train()
    rel,_,r=train_relation()
    gate,_,g=retrain()
    print(json.dumps(dict(model=m,relation=r,gate=g,training_wall=time.monotonic()-start)),file=sys.stderr)
    for row in regression(model,rel,gate):
        print(json.dumps(row,separators=(',',':')))
    print('wall including fit',time.monotonic()-start,file=sys.stderr)
