"""Counterfactual practice. Reset once per paid test, no privileged labels in features."""
import json
from pathlib import Path
from random import Random
import sys
from time import process_time
import numpy as np
from lab.requirements import features,transform
from work.route import canonical,commit_once,digest
from .host import world,trial,outcomes

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
GROUPS=range(20,28)
CUTS=(100,1000,10000)


def lesson(h,j):
    rng=Random(762111+h*10000+j)
    seed=900000+h*10000+j
    law=world(seed,'spend' if j%2 else 'return',width=2 if j%4<2 else 4)
    n=rng.randint(1,24)
    tape=[]
    for _ in range(n):
        i=rng.randrange(5)
        m=255
        for k in rng.sample(range(8),rng.randint(1,3)):
            m-=1<<k
        a,b=outcomes(law,trial(i,m,0))
        tape.append([i,m,a])
    targets=[1-outcomes(law,trial(i,255^(1<<k),0))[0] for i in range(5) for k in range(8)]
    return tape+[[-1,0,0]]*(24-n),targets,n+40


def learn(h):
    rng=np.random.default_rng(89715+h)
    totals={k:[np.eye(128),np.zeros(128)] for k in ('live','solo','shuffle')}
    records=[]
    paid=0
    t=process_time()
    for i in range(0,CUTS[-1],100):
        batch=[lesson(h,j) for j in range(i,i+100)]
        data,labels,cost=zip(*batch)
        paid+=sum(cost)
        z=features(data)
        y=np.array(labels,dtype=float).ravel()
        x=transform(z)
        for k in totals:
            u=x if k!='solo' else transform(z,False)
            totals[k][0]+=u.T@u
            totals[k][1]+=u.T@(rng.permutation(y) if k=='shuffle' else y)
        if i+100 in CUTS:
            w={k:np.linalg.solve(a,b).tolist() for k,(a,b) in totals.items()}
            records.append(dict(group=h,n=i+100,tests=paid,weights=w,cpu=process_time()-t,
                                last=digest(canonical(batch)),price=paid*14))
    return records


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for h in map(int,sys.argv[1:]):
        if h not in GROUPS:
            raise ValueError('unknown group')
        f=TMP/f'practice{h}.jsonl'
        if not f.exists():
            commit_once(f,b''.join(canonical(row)+b'\n' for row in learn(h)))
        print(h,flush=True)
