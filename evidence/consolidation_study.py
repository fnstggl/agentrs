"""Boundary consolidation with equal-step controls. Development only."""
import json
import time
import sys
import numpy as np
import torch

from compose_study import make, law, switched, memory, C, history, B, host, r
from convention_study import CV, simulate
from swm2.v3gpu.consolidate import consolidate


def run(i,origin,n):
    seed=origin+i*1000
    t=time.process_time()
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,(i//3)%2==0)
    a=memory(seed,f)[0]
    ops={}
    for count,mode in [(16,'new'),(4,'repeat')]:
        b=memory(seed+100,g,count==4)[0]
        x,y=history(seed+100,g,count)
        if count==4:
            x,y=x.repeat(4,1,1),y.repeat(4,1)
        ops[mode]=b
        ops[mode+'_fixed']=consolidate(b,x,y,False)
        ops[mode+'_sharp']=consolidate(b,x,y)
    train=time.process_time()-t
    rows=[]
    for case,j in [('switch',1),('compose',2)]:
        for k in range(n):
            ident=seed+200+j*30+k
            x,y,_=make(ident,f,g,case)
            # Freeze the support selected by the original search.
            _,ix,_,_=simulate((a,ops['new']),C.Search(),x,y)
            # For fixed rows, the search at a prefix does not depend on earlier fits.
            # Directly run the episode at that prefix with no additional purchases.
            h=host(x,y)
            paths={name:[] for name in ops}
            for m in (8,16,32):
                for row in ix[len(h.y)-8:m-8]:
                    h.buy(row)
                assert len(h.y)==m
                for name,op in ops.items():
                    bank=(a,op)
                    p,_,_=r.E.research_episode(bank,h,0,None,policy=CV.conventions(bank))
                    loss=(r.E.deploy(p,h,None,None,x[56:])-y[56:]).square().mean()
                    paths[name].append(round(float(loss),7))
            rows.append(dict(case=case,seed=ident,loss=paths))
    return dict(i=i,seed=seed,rows=rows,train=train,cpu=time.process_time()-t)


if __name__=='__main__':
    origin,n=map(int,sys.argv[1:3])
    for i in map(int,sys.argv[3:]):
        print(json.dumps(run(i,origin,n),separators=(',',':')),flush=True)
