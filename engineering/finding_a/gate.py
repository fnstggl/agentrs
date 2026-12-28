"""Additional label access in the mixer, matched prediction inputs and training data."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import time
import numpy as np
from calibrate import train,features,early_features,sci

NAMESPACE=713964
CASES=96
BUDGETS=(8,16,24,32,48,64)
def worker(idx):
    start=time.process_time()
    seed=6180+idx
    fits={}
    labels={}
    for gate in ('full','early','blind'):
        for n,h,l in train(seed,'related',(32,2048,8192),gate=gate):
            fits[gate+str(n)]=h[:,:,0]
            assert labels.setdefault(n,l)==l
    results={}
    for j,family in enumerate(('switch','wave')):
        rows={}
        for i in range(CASES):
            x,y=sci.world([NAMESPACE,idx,j,i],family)
            for k,n in enumerate(BUDGETS):
                z=np.vstack([x[:n],x[64:]])
                preds,ens,g=features(z,y[:n])
                early=early_features(z,y[:n])
                curves={'ensemble':ens}
                for name,mat in fits.items():
                    active=g if name.startswith('full') else early if name.startswith('early') else g[[0,-3]]
                    curves[name]=preds[:,1:]@(active@mat)
                curves['freeze8']=preds[:,1:]@(early@fits['full8192'])
                for name,pred in curves.items():
                    val=rows.setdefault(name,np.zeros((CASES,len(BUDGETS))))
                    val[i,k]=np.mean((pred-y[64:])**2)
        results[family]={k:v.mean(0).tolist() for k,v in rows.items()}
    return dict(seed=seed,errors=results,labels=labels,cpu=time.process_time()-start)

if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        streams=list(pool.map(worker,range(16)))
    data=dict(budgets=BUDGETS,namespace=NAMESPACE,cases=CASES,streams=streams)
    with Path(sys.argv[1]).open('x') as out:
        json.dump(data,out,allow_nan=False)
