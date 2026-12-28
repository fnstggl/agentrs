"""Equal total weight on the objective, fewer unique episodes."""
from concurrent.futures import ProcessPoolExecutor
import sys
import json
from pathlib import Path
import time
import numpy as np
from calibrate import train,apply,sci
from repeat import NAMESPACE,CASES

def worker(idx):
    seed=5570+idx
    start=time.process_time()
    fits={str(k):h for k,h,l in train(seed,'related',(32,128,512,2048),replay_to=8192)}
    results={}
    for f,family in enumerate(('switch','wave')):
        rows=[]
        for j in range(CASES):
            x,y=sci.world([NAMESPACE,idx,f,j],family)
            pred=apply(fits,np.vstack([x[:32],x[64:]]),y[:32])
            rows.append({k:float(np.mean((p-y[64:])**2)) for k,p in pred.items()})
        results[family]={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return dict(seed=seed,errors=results,cpu=time.process_time()-start)

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(worker,range(16)))
    with Path(sys.argv[1]).open('x') as out:
        json.dump(rows,out,allow_nan=False)
