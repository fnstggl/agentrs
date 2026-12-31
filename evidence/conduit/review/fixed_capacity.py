"""Structural distinguishability bounds on the public blind schedules only."""
import json
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
if __package__:
    from .support import fixed_bound,LAWS,class_order
else:
    from support import fixed_bound,LAWS,class_order


def orders(method,seed):
    r=np.random.default_rng(seed)
    if method=='uniform':
        return r.integers(1<<30,size=(30,8)).tolist()
    probs=[.25,.35,.4,.45,.50,.55,.6,.7]
    queue=[class_order()]
    for i in range(29):
        frames=r.random((8,30))
        queue.append([sum(1<<j for j,t in enumerate(row) if t<probs[i%8])
                      for row in frames])
    return queue


def census():
    data={}
    for name in ['uniform','density']:
        tapes=[orders(name,i) for i in range(82100,82108)]
        for law in LAWS:
            for n in (16,32):
                data[f'{name}/{law}/{n}']=[fixed_bound(law,t[:n-2]) for t in tapes]
    return data


if __name__=='__main__':
    print(json.dumps(census(),sort_keys=True,separators=(',',':')))
