"""Train on simulated products of graphs induced from single devices.
No recipient or evaluator simulator used to produce artificial experiences.
"""
from itertools import product
from word_agent import deploy_from_arrays,interact,deploy
from word_mine import combine,library
from word_eval import history
import numpy as np
import json

def train():
    bank,log=history(77000,32)
    # No blocked transitions in these practice worlds.
    lib=library(bank)
    policies=list(product((0.,.5),repeat=3))+[(1.,1.,1.)]
    trials=[]
    for j in range(96):
        rng=np.random.default_rng(201000+j)
        i,k=rng.choice(len(bank),2,replace=False)
        table=np.asarray(combine(bank[i],bank[k]))
        run=deploy_from_arrays(table,rng.integers(4,size=len(table)))
        queries=rng.integers(4,size=(64,14))
        y=[run(q)[-1] for q in queries]
        scores=[]
        for mode in ("live","blind"):
            cur=[]
            for policy in policies:
                t,r=interact(lib,run,j+80400,mode,list(policy))
                model=deploy(lib,r[-1]["idx"],t)
                cur.append(int((model(queries)==y).sum()))
            scores.append(cur)
        trials.append(scores)
    means=np.mean(trials,0)/64
    return dict(history=log,bank=len(bank),policies=policies,means=means.tolist(),
                live=policies[means[0].argmax()],blind=policies[means[1].argmax()],
                all_jobs=trials)


if __name__=="__main__":
    print(json.dumps(train(),separators=(",",":")))
