import json,time,sys
import numpy as np
from induction import practice
from experiment import teacher

def load():
    with open('weights.json') as fp:
        return [[np.array(v) for v in model] for model in json.load(fp)]

if __name__=='__main__':
    seed=52041
    t=time.process_time()
    model,n=practice(np.random.default_rng(seed),640)
    a=time.process_time()
    print(seed,n,a-t,flush=True)
    buyer,blind,ledger=teacher(model,np.random.default_rng(seed+1),256)
    with open('weights.json','x') as f:
        print(json.dumps([[v.tolist() for v in b] for b in [model,buyer,blind]],separators=(',',':')),file=f)
    print(256,ledger,time.process_time()-a)
