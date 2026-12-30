"""Prior-preserving strong conventional fits. No evaluation outcomes or seeds."""
from random import Random
import numpy as np
from lab.bench import MASK,FEED,proposals,evaluate


def competitor(state):
    keep,w,p,flip=state
    if keep:
        return [*map(int,FEED),0]
    if w[0].sum()>1-1.e-10:
        # Stock at the last station has independent bit marginal q under returns.
        from math import prod
        kernel=np.array([8817**(n-3)*10000**(6-n) for n in range(3,7)],dtype=object)
        size=np.array([int(i).bit_count() for i in range(256)])
        eligible=p[0]>0
        mult=np.zeros((5,len(MASK)),dtype=object)
        for allowed in eligible:
            count=allowed.sum(1).tolist()
            if all(count):
                for i,n in enumerate(count):
                    mult[i]+=allowed[i]*int(prod(count)//n)
        expected=mult@kernel[size[MASK[:,None]|MASK[None,:]]-3]
        choices=[]
        for c in np.flatnonzero(w[0]>0):
            value=np.where(eligible[c],expected,-1)
            pick=value.argmax(1)
            choices.append((value.max(1).sum(),[*MASK[pick].tolist(),0]))
        return max(choices,key=lambda x:x[0])[1]
    rng=Random(88570)
    def mask(p):
        return sum((rng.random()<p)<<j for j in range(8))
    design=[[mask(.72),256+rng.randrange(5),261+mask(.35),256+rng.randrange(5),
             261+mask(.35),256+rng.randrange(5)] for _ in range(512)]
    candidates=proposals(state,1942,512)
    pred=evaluate(candidates,design)
    risk=np.square(pred-pred.mean(0)).sum(1)
    return candidates[risk.argmin()].tolist()
