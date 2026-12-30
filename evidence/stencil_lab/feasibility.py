from .texture import sample,device,KINDS
from .fit import fit,deploy,Fit,canonical
from .screen import accuracy
import numpy as np
import json

def pilot(seed,kind):
    X,y=sample(seed,kind,[0])
    Q,w=sample(seed,kind,[1,2])
    spec,flip=device(seed,kind)
    out={}
    for n in (16,32):
        x,v=X[:n*16],y[:n*16]
        best,stats=fit(x,v)
        near=spec
        if spec:
            # For the diagnostic only, give correct arity and start one
            # edge away in each group. All data are paid, no goal access.
            rng=np.random.default_rng(seed+103)
            used=set(j for g in spec for j in g)
            fresh=list(set(range(169))-used)
            rng.shuffle(fresh)
            src=canonical([g[:-1]+(fresh[i],) for i,g in enumerate(spec)])
            near=Fit(x,v).climb(src,rng)
        cold=deploy(dict(ordinary=best,privileged=near,oracle=spec,fixed=()),x,v,Q)
        scores={a:accuracy(p['mask'],w) for a,p in cold.items()}
        assert sum(scores['oracle'])==256
        out[n]=dict(best=best,bill=stats,near=near,cold=cold,correct=scores)
    return dict(seed=seed,kind=kind,records=out)

if __name__=='__main__':
    for seed in range(1000,1008):
        for k in KINDS:
            print(json.dumps(pilot(seed,k),separators=(',',':')),flush=True)
