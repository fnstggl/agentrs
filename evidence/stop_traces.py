"""Measure the option to buy more evidence inside the live graph search."""
import sys
import json
import time
import numpy as np
import torch
from probe_study import r,P,A,C,CV,law,memory,switched,make,history,path
from assembly_study import host


class Recorder:
    def __init__(self,rule=None):
        self.rows=[]
        self.rule=rule

    def __call__(self,row):
        self.rows.append(row)
        return False if self.rule is None else self.rule(row)


def learned_bank(seed,i):
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,False)
    old=memory(seed,f)[0]
    init=memory(seed+100,g)[0]
    parts,log,_=path(seed,g,P.start(init,seed+345),'open',4)
    b=P.calibrate(parts[-1],*history(seed+100,g))
    return f,g,(old,b)


def episode(x,y,bank,rule=None,active=True,force=()):
    h=host(x,y)
    recorder=Recorder(rule)
    policy=CV.conventions(bank,C.Search(active=active,forced=force,controller=recorder))
    p,tr,st=r.E.research_episode(bank,h,8,None,policy=policy)
    def score(art,n):
        z=A.Host(h.X[:n],h.y[:n],h.offers,None)
        pred=r.E.deploy(art,z,None,None,x[56:])
        return round(float((pred-y[56:]).square().mean()),7)
    # Evaluate only after all purchases.
    losses=[score(z['before'],8+i) for i,z in enumerate(tr)]+[score(p,len(h.y))]
    return dict(features=recorder.rows,loss=losses,ids=[z['row'] for z in tr],
                fits=st['fits'],changed=bool(tr and p.tree!=tr[0]['before'].tree))


def novel(seed,f,g):
    # The two children share an operation different from the parent.
    # This nesting was absent from the training trajectories of the policy.
    rng=np.random.default_rng(seed)
    X=rng.uniform(-1,1,(152,5))
    a,b,c,d=rng.choice(5,4,replace=False)
    if rng.random()<.5:
        f,g=g,f
    y=f(g(X[:,a],X[:,b]),g(X[:,c],X[:,d]))
    y=y*rng.choice([-1,1])*rng.uniform(.7,1.4)+rng.uniform(-.5,.5)+rng.normal(0,.03,len(X))
    return torch.tensor(X,dtype=torch.float32),torch.tensor(y,dtype=torch.float32),None


def run(i,origin,n,rule=None):
    seed=origin+2000*i
    t=time.process_time()
    f,g,bank=learned_bank(seed,i)
    train=time.process_time()-t
    out=[]
    for j,c in enumerate(('compose','switch') if rule is None else ('compose','switch','new')):
        for k in range(n):
            ident=seed+600+j*50+k
            x,y,_=novel(ident,f,g) if c=='new' else make(ident,f,g,c)
            v=episode(x,y,bank)
            row=dict(seed=ident,case=c,**v)
            if rule is not None:
                row['passive']=episode(x,y,bank,active=False)['loss']
                t0=time.process_time()
                live=episode(x,y,bank,rule)
                row['live_s']=time.process_time()-t0
                m=len(live['ids'])
                assert live['ids']==v['ids'][:m] and live['loss']==v['loss'][:m+1]
                row.update(bought=m,used=live['fits'],revised=live['changed'])
            out.append(row)
    return dict(seed=seed,idx=i,cpu=time.process_time()-t,train=train,rows=out)


if __name__=='__main__':
    a,n=map(int,sys.argv[1:3])
    for i in map(int,sys.argv[3:]):
        print(json.dumps(run(i,a,n),separators=(',',':'),allow_nan=False),flush=True)
