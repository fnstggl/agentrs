"""Follow-up. Contrast the same learner on different streams of experience."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import sys
import json
import numpy as np
from calibrate import train,apply,stack,COUNTS,sci

MODES = ('original','related','recurring')
BUDGETS = (8,16,32,64)
NAMESPACE = 463291
CASES = 96

def worker(idx):
    seed = 5570+idx
    start=time.process_time()
    fits={}
    labels={}
    fit_times={}
    for mode in MODES:
        t=time.process_time()
        for n,h,l in train(seed,mode,COUNTS):
            fits[f'{mode}{n}']=h
            fit_times[f'{mode}{n}']=time.process_time()-t
            assert labels.setdefault(n,l)==l
    results={}
    for f,family in enumerate(('switch','wave')):
        rows={}
        for j in range(CASES):
            x,y=sci.world([NAMESPACE,idx,f,j],family)
            for t,n in enumerate(BUDGETS):
                z=np.vstack((x[:n],x[64:]))
                preds=apply(fits,z,y[:n])
                preds['fixed_raw']=stack.predict({},z,np.zeros(len(z)),np.arange(n),y[:n],'bayes')[-16:]
                for k,p in preds.items():
                    a=rows.setdefault(k,np.zeros((CASES,len(BUDGETS))))
                    a[j,t]=np.mean((p-y[64:])**2)
        results[family]={k:v.mean(0).tolist() for k,v in rows.items()}
    return dict(seed=seed,errors=results,labels=labels,times=fit_times,cpu=time.process_time()-start)

if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        streams=list(pool.map(worker,range(16)))
    data=dict(budgets=BUDGETS,counts=COUNTS,namespace=NAMESPACE,cases=CASES,streams=streams)
    with Path(sys.argv[1]).open('x') as fd:
        json.dump(data,fd,allow_nan=False)
