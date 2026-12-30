from time import process_time
import json
import numpy as np
from .bench import X,D,initial,source
from lab.circuit_search import Search,calc,fit,canonical

def evaluate(t,y,ids,ask):
    v=calc(t,X)
    a,b=fit(v[ids],y[ids])
    errors=np.abs(a*v[ask]+b-y[ask])/abs(y[-1]-y[0])
    return dict(mae=float(errors.mean()),within=float(np.mean(errors<=.01)),worst=float(errors.max()))

def screen(seed):
    ids=initial(seed)
    more=np.random.default_rng(seed+1).permutation(np.setdiff1d(np.arange(len(X)),ids))
    ids.extend(map(int,more[:24]))
    t,y=source(seed)[0]
    assert np.max(np.abs(y-(calc(t,X)*fit(calc(t,X),y)[0]+fit(calc(t,X),y)[1])))<2e-6
    for n in (16,32):
        start=process_time()
        s=Search(D,seed).go(X[ids[:n]],y[ids[:n]],80)
        pred=s.result()
        print(json.dumps(dict(seed=seed,n=n,**evaluate(pred,y,ids[:n],more[24:]),exact=pred==canonical(t),
                              train=float(np.sqrt(s.loss.min())),work=s.work,time=process_time()-start)),flush=True)

if __name__=='__main__':
    for h in range(133,141):screen(h)
