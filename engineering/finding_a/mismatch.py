"""Post hoc falsifier. Reopen the old practice priors to unresolved variation."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import sys
import json
import numpy as np
from moments import read,fit,sci
from benchmark import COUNTS,NAMESPACE,TRIALS

def allow_unexplained(heads,fractions=(0.,.1,.35,.7,1.)):
    white=np.zeros_like(heads)
    white[:,-1]=1.
    return np.vstack([(1.-p)*heads+p*white for p in fractions])

def worker(idx):
    start=time.process_time()
    seed=1570+idx
    banks={str(k):h for k,h,_ in fit(seed,COUNTS,False)}
    data={'seed':seed,'noise':{c:h[:,-1].tolist() for c,h in banks.items()}}
    for j,f in enumerate(('switch','wave','null')):
        rows=[]
        for i in range(TRIALS):
            x,y=sci.world([NAMESPACE,idx,j,i],f)
            z=np.vstack((x[:32],x[64:]))
            row={}
            for c,h in banks.items():
                trial=[('base',h),('mix',allow_unexplained(h)),('floor',allow_unexplained(h,[.35]))]
                for code,alt in trial:
                    preds,ws=read(alt,z,y[:32],True)
                    row[code+c]=float(np.mean((ws@preds-y[64:])**2))
                    if code=='mix':
                        row['fraction'+c]=float(ws.reshape(5,3).sum(1)@np.array([0.,.1,.35,.7,1.]))
            rows.append(row)
        data[f]={k:float(np.mean([row[k] for row in rows])) for k in rows[0]}
    data['cpu']=time.process_time()-start
    return data

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(worker,range(16)))
    for k in ('noise','switch','wave','null'):
        print(k,{m:np.round(np.mean([r[k][m] for r in rows],0),4).tolist() for m in rows[0][k]})
    with Path(sys.argv[1]).open('x') as out:
        json.dump(rows,out,allow_nan=False)
