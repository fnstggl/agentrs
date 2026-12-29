"""Fresh experiments varying hypothesis capacity and query objective."""
import argparse
import time
import json
import torch
import numpy as np
from switchboard import SW,KINDS,environment,loss,r
from summarize import paired


def run(n,seed):
    tic=time.process_time()
    arms={'growing':(2,5,'entropy'),'fixed4':(4,4,'entropy'),
          'fixed5':(5,5,'entropy'),'graph_only':(2,5,'information'),
          'passive':(2,5,'passive')}
    records={}
    for k in KINDS:
        data=[]
        for j in range(seed,seed+n):
            row=[]
            for name,(a,b,policy) in arms.items():
                env,y=environment(j,k)
                art,trace,s=r.E.research_episode(SW.Capacity(a,b),env,24,None,policy=policy)
                lp=r.E.deploy(art,env,None,None,None)
                assert len(trace)==24 and len(env.y)==32
                assert len(art.weights)==len(art.edges)+1
                assert torch.isfinite(lp).all()
                assert torch.allclose(lp.exp().sum(1),torch.ones(len(y)),atol=1e-6)
                # Independent refit equivalence for a random-free truth model
                prob,_,_,_=SW.posterior(SW.language(10,s.width),env.x,env.y,env.ask)
                torch.testing.assert_close(prob,lp.exp()[:,1],atol=2e-6,rtol=1e-5)
                row.append([loss(lp,y),float((lp.argmax(1)==y).float().mean()),s.width,s.touched,len(art.edges)])
            data.append(row)
        d=np.array(data)
        records[k]=dict(means=dict(zip(arms,d.mean(0).round(6).tolist())),
            gain={a:paired(d[:,i,0]-d[:,0,0]) for i,a in enumerate(arms)},
            rows=d.round(7).tolist())
    return dict(arms=list(arms),columns=['loss','accuracy','width','graphs examined across steps','graphs exported'],
                n=n,seed=seed,cpu_s=time.process_time()-tic,results=records)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',type=int)
    p.add_argument('seed',type=int)
    a=p.parse_args()
    print(json.dumps(run(a.groups,a.seed),separators=(',',':'),allow_nan=False))
