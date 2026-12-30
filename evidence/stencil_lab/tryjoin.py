"""Unscored search checks on pilot only."""
import json,numpy as np
from pathlib import Path
from .texture import sample
from .join import solve,candidates

def weights():
    with np.load(Path(__file__).with_name('weights.npz')) as archive:
        return tuple(archive[k] for k in ('p0','p1','p2','p3','p4'))

if __name__=='__main__':
    net=weights()
    candidates()
    for seed in range(1000,1008):
        X,y=sample(seed,'three',[0])
        first,early=solve(X[:128],y[:128],net,starts=2,dojoin=False)
        for n in (256,512):
            for name in ('continue','cold','plain'):
                g,b=solve(X[:n],y[:n],net,'plain' if name=='plain' else 'learn',
                        early['front'] if name=='continue' else ())
                print(json.dumps(dict(seed=seed,n=n,name=name,best=g,log=b),separators=(',',':')),flush=True)
