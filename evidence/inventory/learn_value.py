"""Practice trials with future job utility, simultaneous candidate commitments."""
from random import Random
from time import process_time
import sys
import numpy as np
from lab.utility import sample,features
from lab.bench import evaluate
from lab.graph import check
from .host import outcomes,trial,goals,world
from .screen import public_design
from .practice import GROUPS,TMP
from work.route import canonical,commit_once


def learn(h,n=1000):
    t=process_time()
    rng=Random(66187+h)
    draw=np.random.default_rng(12311+h)
    scramble=np.random.default_rng(3394+h)
    gram=np.eye(49)
    cross=np.zeros((49,2))
    design=public_design()
    for j in range(n):
        seed=2100000+h*1000+j
        law=world(seed,'return' if j%2 else 'spend',width=2 if j%4<2 else 4)
        rows=[]
        for step in range(16):
            if step<8:
                key=[step%5,255*(step%2),1]
            else:
                m=255-sum(1<<i for i in rng.sample(range(8),rng.randint(1,3)))
                key=[rng.randrange(5),m,0]
            rows.append([key,outcomes(law,trial(*key))])
        batch=sample(rows,draw)
        x=features(batch,design)
        future=goals(seed)[:32]
        guess=evaluate(batch,future)
        paid=np.array([outcomes(law,w)[-1] for w in future])
        quality=(guess==paid).mean(1)
        x-=x.mean(0)
        quality-=quality.mean()
        gram+=x.T@x
        cross+=x.T@np.column_stack([quality,scramble.permutation(quality)])
    w=np.linalg.solve(gram,cross)
    # Each subsequent job has 3 switch masks, 3 actions, reset and final read.
    return dict(group=h,episodes=n,bench=n*16,mixed=n*32,charge=n*(16*14+32*29),
                candidate_jobs=128*160*n,live=w[:,0].tolist(),shuffle=w[:,1].tolist(),cpu=process_time()-t)


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        f=TMP/f'utility{h}.json'
        if not f.exists():
            commit_once(f,canonical(learn(h)))
        print(h,flush=True)
