"""Post hoc sensitivity to matched class count and the best fixed weight in hindsight."""
import csv
import json
import time
from pathlib import Path
import numpy as np

from probe import world
from reject import sequence
from transfer import run


def check():
    rows = {}
    with Path("reject.tsv").open() as f:
        for line in csv.DictReader(f,delimiter='\t'):
            if line["n"]=="32":
                rows[int(line["seed"]),line["kind"]] = line
    weights = np.linspace(0,1,101)[:,None]
    results = []
    for i in range(4):
        base=647293+1000*i
        reps,_=run(base)
        for j in range(32):
            seed=base+500+j
            x,y,q,t,k,_ = world(seed)
            _,u,_,v,h,_ = world(seed,True)
            if h!=k or k==1:
                continue
            for name,labels,truth in (('order',y,t),('codebook',u,v)):
                trust, pred = sequence(x,labels,q,k,reps,seed)[32]
                a,b=pred[:, np.arange(len(q)),truth]
                grid=-np.log((1-weights)*a+weights*b).mean(1)
                loss=-np.log((1-trust)*a+trust*b).mean()
                assert abs(loss-float(rows[seed,name]['online'])) < 1.e-5
                results.append(dict(stream=i, seed=seed, family=name, classes=k,
                                    online=loss, grid=grid))
    matrix=np.stack([q['grid'] for q in results])
    opt=np.argmin(matrix.mean(0))
    info = dict(pairs=len(results)//2, best_fixed_weight=float(weights[opt,0]),
                fixed_loss=float(matrix[:,opt].mean()),
                online_loss=float(np.mean([q['online'] for q in results])),
                stream_gains=[float(np.mean([q['grid'][opt]-q['online'] for q in results if q['stream']==i])) for i in range(4)])
    info['description']='Same paired examples as reject.tsv, restricted to equal class counts of at least two. Fixed transfer weight chosen in hindsight by pooled loss on this very panel. Stream differences descriptive only.'
    return info


if __name__ == '__main__':
    t0=time.process_time()
    result=check()
    result['cpu_s']=round(time.process_time()-t0,3)
    Path("sensitivity.json").write_text(json.dumps(result,indent=2)+'\n')
    print(result)
