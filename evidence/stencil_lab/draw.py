"""Second and last visual development draw. Learn from prefixes only."""
import json,resource,sys
from time import process_time_ns
import numpy as np
from .texture import sample,KINDS
from .fit import deploy
from .screen import accuracy,number
from .join import solve,candidates
from .tryjoin import weights

def ledger():
    t=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time_ns()+round(1e9*(t.ru_utime+t.ru_stime))

def cut(g):
    if not g:return g
    unused=next(i for i in range(169) if all(i not in row for row in g))
    return ((unused,)+g[0][1:],)+g[1:]

def learn(X,y,net):
    records={}
    def search(tag,x,v,*args,**kw):
        g,b=solve(x,v,net,*args,**kw)
        records[tag]=dict(graph=g,bill=b)
        return g,b['front']
    first,front=search('prefix',X[:128],y[:128],starts=2,dojoin=False)
    locked,state=search('lock',X[:256],y[:256],front=front,starts=4)
    replay,_=search('repeat',np.tile(X[:128],(2,1)),np.tile(y[:128],2),front=front,starts=4)
    arms={}
    for n,k in [(16,6),(32,10)]:
        x,v=X[:16*n],y[:16*n]
        base=dict(fixed=(),prefix=first,lock=locked,repeat=replay,
                  cut=cut(locked),restore=locked,sham=locked[::-1])
        if n==32:
            base['updated']=search('updated',x,v,front=state,starts=4)[0]
        for m in ('learn','plain','shuffled','random'):
            r,b=search(m+str(n),x,v,mode=m,starts=k)
            base[m]=r
            if m in ('plain','learn'):
                a=records[m+str(n)]['bill']
                choices=[(e[3],e[2]) for e in a['attempts']]
                base[m+'_local']=min(choices+[(min(np.sum(x[:,84]^v),np.sum(x[:,84]^v^1)),())])[1]
        arms[n]=base
    return records,arms

def panel(seed,kind,net):
    X,y=sample(seed,kind,[0])
    t=ledger()
    rec,arms=learn(X,y,net)
    search_ns=ledger()-t
    # No goal pixels loaded before selections for both caps are final.
    Q,w=sample(seed,kind,[1,2])
    scores={}
    for n,graphs in arms.items():
        t=ledger()
        result=deploy(graphs,X[:16*n],y[:16*n],Q)
        ns=ledger()-t
        assert result['lock']==result['restore']
        assert result['lock']['mask']==result['sham']['mask']
        scores[n]=dict(graphs=graphs,cold=result,deploy_ns=ns,
                       correct={a:accuracy(b['mask'],w) for a,b in result.items()})
    assert scores[16]['cold']['lock']['sha']==scores[32]['cold']['lock']['sha']
    return dict(seed=seed,kind=kind,truth=number(w),responses=number(y),search_ns=search_ns,
                search=rec,scores=scores)

if __name__=='__main__':
    net=weights()
    t=ledger()
    print(json.dumps(dict(shared_candidates=len(candidates()),setup_ns=ledger()-t)),flush=True)
    for seed in range(2000,2016):
        for kind in KINDS:
            print(json.dumps(panel(seed,kind,net),separators=(',',':')),flush=True)
