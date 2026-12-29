"""A cheap hand-designed diagnostic. Infer a sign without recipient labels.

In this generator both conditional branches increase along the first
coordinate for a fixed branch. This engineered shortcut can orient the
second unit. It is not an assumption the general investigator may make.
"""
import argparse
import json
import time

import numpy as np
import torch

from convention_study import law, switched, memory, C, probe


def identify(seed,i):
    t=time.process_time()
    rng=np.random.default_rng(seed+400)
    law(rng,[0,2,3][i%3])
    g=switched(rng,(i//3)%2==0)
    op=memory(seed+100,g)[0]
    x=torch.linspace(-1,1,64)
    with torch.no_grad():
        slope=float(x@C.calc(op,x,x*0)/(x@x))
    return dict(index=2*int(slope<0),slope=slope,probe=probe(op,g),seconds=time.process_time()-t)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    a=p.parse_args()
    out={}
    for i in range(12):
        s=a.seed+1000*i
        out[s]=identify(s,i)
    print(json.dumps(out,indent=2))
