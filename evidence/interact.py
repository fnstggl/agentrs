"""Collect real action consequences under paired exploration, for fitted Q training."""
import argparse
import copy
import time
from types import SimpleNamespace
import torch
import numpy as np
from panels import groups, r, P, score, history, AdaptiveMemory


def branch(s,env):
    other,host=copy.copy(s),copy.copy(env)
    other.logit=s.logit.clone()
    other.events=list(s.events)
    other.count=s.count.clone()
    host.actions=env.actions.clone()
    return other,host


def outcome(s,env,y):
    graph=s.graphs()
    pred=[r.E.deploy(g,env,None,None,None) for g in graph]
    return s.features(graph),torch.stack([score(p,y) for p in pred],1)


@torch.no_grad()
def collect(seed,n,mem):
    rng=np.random.default_rng(seed)
    for j in range(0,n,4):
        g,R,y=groups(seed+j//4,min(4,n-j))
        i=torch.arange(len(y))
        env=P.Study(r.bench(g,R,i))
        s=P.Beliefs(env.inputs,mem)
        path=torch.tensor(rng.uniform(size=(6,len(i)))<rng.choice([.05,.5,.95],size=len(i))).long()
        x0,l0=outcome(s,env,y)
        X,L=[],[]
        for t in range(6):
            p=s.forecast()
            x,l=[],[]
            for action in [path[t],1-path[t]]:
                u,v=branch(s,env)
                rows,labels=v.pay(action,6)
                u.observe(action,rows,labels,p)
                fe,lo=outcome(u,v,y)
                x.append(fe)
                l.append(lo)
            X.append(torch.stack(x,1))
            L.append(torch.stack(l,1))
            a=path[t]
            s.observe(a,*env.pay(a,6),p)
            assert torch.equal(s.count,env.actions) and torch.equal(s.y,env._y)
        yield dict(x0=x0,l0=l0,path=path.T,X=torch.stack(X,1),L=torch.stack(L,1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file')
    p.add_argument('seed',type=int)
    p.add_argument('n',type=int)
    args=p.parse_args()
    t=time.process_time()
    mem=AdaptiveMemory().fit(history())
    data=[]
    for part in collect(args.seed,args.n,mem):
        data.append(part)
        print(len(data),time.process_time()-t,flush=True)
    np.savez_compressed(args.file,cpu_s=time.process_time()-t,seed=args.seed,
                        **{k:torch.cat([d[k] for d in data]).numpy() for k in data[0]})
