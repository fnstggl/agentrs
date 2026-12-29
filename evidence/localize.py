"""Post-hoc diagnosis of oblique instructions at the same support and tree.

Uses the known simulator only inside the judge. No optimization on queries.
"""
import json
import time

import torch
import numpy as np

from compose_study import law,switched,memory,make,C,r,host
from diagnose_assembly import Exact,actual
from convention_study import simulate


def inspect(i):
    t=time.process_time()
    seed=867000+1000*i
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,(i//3)%2==0)
    a=memory(seed,f)[0]
    b=memory(seed+100,g)[0]
    z=memory(seed+100,g,True)[0]
    rows=[]
    for k in range(4):
        ident=seed+260+k
        x,y,roles=make(ident,f,g,'compose')
        _,ix,_,_=simulate((a,b),C.Search(),x,y)
        h=host(x,y)
        for j in ix:
            h.buy(j)
        truth=actual(ident,roles,'compose')
        def errors(ops):
            p=C.Program(truth,ops,.03)
            pr=r.E.deploy(p,h,None,None,x[56:])
            return (pr-y[56:]).square()
        models={'actual':(a,b),'known_second':(a,Exact(g)),'known_first':(Exact(f),b),
                'repeated':(a,z),'known_both':(Exact(f),Exact(g))}
        loss={name:errors(pair) for name,pair in models.items()}
        root,l,u=truth
        # True arguments at the input to the conditional function.
        X=x[56:]
        xx,yy=X[:,l[1]],X[:,l[2]]
        if root:
            left=C.calc(Exact(f),xx,yy)
            right=C.calc(Exact(g),X[:,u[1]],X[:,u[2]])
            inputs=[(X[:,u[1]],X[:,u[2]]),(left,right)]
        else:
            inputs=[(xx,yy)]
        # Derive actual decision boundary for error localization only.
        p=np.random.default_rng(seed+400)
        law(p,[0,2,3][i%3])
        p.uniform(.82,1.18,3)
        slope,shift=(0.,0.) if (i//3)%2==0 else (p.uniform(.3,.65),p.uniform(-.15,.15))
        margin=torch.stack([(u+slope*v-shift).abs() for u,v in inputs]).amin(0)
        close=margin<.1
        rows.append(dict(seed=ident,mse={k:float(v.mean()) for k,v in loss.items()},
                         near=int(close.sum()),near_sse=float(loss['actual'][close].sum()),
                         total_sse=float(loss['actual'].sum()),worst=float(loss['actual'].max())))
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


if __name__=='__main__':
    print(json.dumps([inspect(i) for i in (4,9)],indent=2))
