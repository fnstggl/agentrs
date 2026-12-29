"""Practice predicting with unresolved graph uncertainty. Candidate predictions
come only from fresh fits. Practice includes masked memory. No history from a
test mechanism enters the memory or the training loss."""
import argparse
import time
import numpy as np
import torch
from panels import r,P,groups,history,AdaptiveMemory
from swm2.v3gpu import routes as RT


@torch.no_grad()
def materialize(seed,count,novel,memory):
    start=time.process_time()
    past=history()
    mem=AdaptiveMemory().fit(past)
    peer=AdaptiveMemory().fit(past[:0])
    data=[]
    for j in range(0,count,4):
        g,R,y=groups(seed+j//4,min(count-j,4),novel)
        env=P.Study(r.bench(g,R,torch.arange(len(y))))
        m=mem if memory=='full' or (memory=='mixed' and j%8==0) else peer
        s=P.Beliefs(env.inputs,m)
        for step in range(7):
            if step in (0,1,3,6):
                art=RT.induce(s,s.graphs())
                pair=RT.candidates(art,s.b,s.x,s.y,s.on,s.b.asked)
                row={}
                for a,(f,lp) in enumerate(pair):
                    sub=slice(a*128,(a+1)*128)
                    row['x'+str(a)]=f
                    row['p'+str(a)]=lp[:,:,sub].half()
                    row['y'+str(a)]=y[:,sub].byte()
                data.append(row)
            if step<6:
                a=torch.ones_like(s.b.k)
                pred=s.forecast()
                s.observe(a,*env.pay(a,6),pred)
    return dict(seed=seed,cpu_s=time.process_time()-start,
                **{k:torch.stack([torch.cat([d[k] for d in data[t::4]]) for t in range(4)],1).numpy() for k in data[0]})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('seed',type=int)
    parser.add_argument('n',type=int)
    parser.add_argument('memory',choices=['full','mixed','peer'])
    parser.add_argument('--novel',action='store_true')
    a=parser.parse_args()
    np.savez(a.name,**materialize(a.seed,a.n,a.novel,a.memory))
