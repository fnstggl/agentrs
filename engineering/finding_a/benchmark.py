"""Finding A. Independent streams. Separate fixed observation budgets, extrapolation and controls."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import json
import time
import numpy as np
from moments import read,fit,known,sci
from finding_a.alt import stack
sys.path.insert(0,str(Path(__file__).resolve().parent/'forensics'))
from intervene import train

COUNTS = (32,128,512,2048,8192)
BUDGETS = (0,8,16,32,64)
FAMILIES = ('switch','wave','null')
NAMESPACE = 817379
TRIALS = 64

def scaled(seed,family):
    """Scale only previously unseen query settings x64: by 1.5, hold mechanism and noise fixed."""
    x,y = sci.world(seed,family)
    rng = np.random.default_rng(seed)
    d = int(rng.integers(4,12))
    raw = rng.normal(size=(80,d))
    np.testing.assert_array_equal(raw,x)
    x[64:] *= 1.5
    a,b,c = (x@rng.normal(size=(d,3))/np.sqrt(d)).T
    if family=='wave':
        target = np.sin(2*a)+np.cos(b+c)
    elif family=='switch':
        target = np.where(a>0,b,c)
    else:
        raise ValueError(family)
    target += .05*rng.normal(size=80)
    np.testing.assert_allclose(target[:64],y[:64])
    return x,target

def predict(x, y, family, params, banks):
    """y consists only of paid labels. Family is used by the privileged control alone."""
    n = len(y)
    stand = sci.standardize(x)
    ids = np.arange(n)
    out = {'zero':np.zeros(16)}
    for arm,p in params.items():
        out[arm] = sci.update(p,stand,np.zeros(80),ids,y)[0][-16:]
    for arm,z in [('fixed_std',stand),('fixed_raw',x)]:
        if n:
            _,experts,_ = stack.design(z,np.zeros(80),ids,y)
            out[arm] = experts[-16:,-1]
            if arm=='fixed_raw':
                out['mixed_raw'] = experts[-16:,-2]
                out['uniform_raw'] = experts[-16:,:-1].mean(axis=1)
        else:
            out.update({k:np.zeros(16) for k in (arm,'mixed_raw','uniform_raw')})
    visible = np.vstack((x[:n],x[64:]))
    out['known'] = known(family,visible,y)
    for name,h in banks.items():
        out[name] = read(h,visible,y)
    if n:
        preds,w = read(banks['b8192'],visible,y,True)
        out['b_uniform'] = preds.mean(0)
        out['b_permute'] = read(banks['b8192'],visible,np.roll(y,1))
        out['b_wrong_weights'] = read(banks['b8192'],visible,np.roll(y,1),True)[1]@preds
    else:
        out.update({k:np.zeros(16) for k in ('b_uniform','b_permute','b_wrong_weights')})
    return out

def worker(idx):
    seed = 1570+idx
    start = time.process_time()
    banks,labels,times = {},{},{}
    for b,code in [(False,'p'),(True,'b')]:
        t = time.process_time()
        for n,h,l in fit(seed,COUNTS,b):
            banks[code+str(n)] = h
            labels[code+str(n)] = l
            times[code+str(n)] = time.process_time()-t
    params = {'ridge':None}
    for code,arm in [('original','original'),('paired','sign_average')]:
        t = time.process_time()
        params[code],labels[code] = train(seed,2048,arm)
        times[code] = time.process_time()-t
        assert labels[code]==labels['b2048']==labels['p2048']
    rows = {}
    for j,f in enumerate(FAMILIES):
        for extrap in ([False,True] if f!='null' else [False]):
            results = {}
            for i in range(TRIALS):
                key = [NAMESPACE,idx,j,i]
                x,y = (scaled if extrap else sci.world)(key,f)
                for k,n in enumerate(BUDGETS):
                    for name,p in predict(x,y[:n],f,params,banks).items():
                        a = results.setdefault(name,np.zeros((TRIALS,len(BUDGETS))))
                        a[i,k] = np.mean((p-y[-16:])**2)
            rows[f+('_far' if extrap else '')] = {name:a.mean(0).tolist() for name,a in results.items()}
    return dict(seed=seed,errors=rows,labels=labels,fit_cpu=times,cpu=time.process_time()-start)

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        streams = list(pool.map(worker,range(16)))
    data = dict(namespace=NAMESPACE, cases_per_family_per_seed=TRIALS, counts=COUNTS,
                budgets=BUDGETS, streams=streams)
    with Path(sys.argv[1]).open('x') as out:
        json.dump(data,out,allow_nan=False)
