"""Post hoc controls. Preserve stream, practice marginals and fixed evaluation cases."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import numpy as np
from representation import D,R,embed,fixed_world,moment,likelihood_predictions,sci

def shuffled(seed):
    ns = 902608
    t = time.process_time()
    rng = np.random.default_rng([ns,seed,2])
    perm = np.random.default_rng([ns,seed,50])
    rot = np.linalg.qr(rng.normal(size=(D,D)))[0]
    m = np.zeros((D,D))
    for i in range(8192):
        x,y = fixed_world([ns,seed,0,i],sci.PRACTICE[i%3])
        z = embed(x[:32],[ns,seed,1,i],rot)
        mixed = perm.permuted(y[:32].reshape(2,-1),axis=1).ravel()
        m += moment(z,mixed)
    w = np.linalg.eigh(m)[1][:,-R:]
    data = {'seed':seed,'overlap':float(np.sum((rot[:R]@w)**2)/R)}
    for f,family in enumerate(('switch','wave')):
        vals = []
        for j in range(64):
            x,y = fixed_world([ns,seed,3,f,j],family)
            z = embed(x,[ns,seed,4,f,j],rot)
            vals.append(np.mean((likelihood_predictions(z@w,32,y[:32])-y[64:])**2))
        data[family] = float(np.mean(vals))
    data['cpu'] = time.process_time()-t
    return data

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(shuffled,range(16)))
    print({k:np.mean([row[k] for row in rows]) for k in rows[0]})
    with Path(sys.argv[1]).open('x') as out:
        json.dump(rows,out,allow_nan=False)
