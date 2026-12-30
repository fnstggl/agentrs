"""Use the existing paid practice episodes to estimate marginal component frequencies.
No ground-truth assignments are used by the estimator.
"""
import json
from random import Random
from time import process_time

import numpy as np
from lab.interlock import all_programs, scores, simulate, check
from .host import offers
from .study import GROUPS, TMP
from work.route import canonical, commit_once


def practice_rows(h):
    g=all_programs()
    allowed=np.flatnonzero((g[:,4]>=0) & (g[:,3]==0) &
               ~((g[:,4]==0)&(g[:,5]==0)) & ~((g[:,4]==1)&(g[:,5]==1)))
    rng=Random(217002+h)
    for j in range(48):
        law=g[[int(rng.choice(allowed))]]
        seq=[[rng.choice([0,63]) for _ in range(7)]+[63*(i%2)] for i in range(8)]
        menu=offers(10000+h,j)
        seq+=menu[:2*(j%4)]+menu[8:]+offers(30510+h,j)
        yield seq,simulate(law,seq)[0]


def frequencies(rows):
    g=all_programs()
    regular=g[6:]
    # Split components, never zero out previously unseen pairs.
    counts=[np.ones(6,dtype=float) for _ in range(7)]
    sizes=[]
    work=0
    for ws,obs in rows:
        predictions=simulate(regular,ws)
        err,_=scores(predictions,obs)
        choices=regular[err==0]
        check(len(choices)>0)
        work+=predictions.size
        sizes.append(len(choices))
        for i,column in enumerate(counts):
            column+=np.bincount(choices[:,i],minlength=6)/len(choices)
    return dict(mass=[(c/c.sum()).tolist() for c in counts],support=sizes,tested=work)


if __name__=='__main__':
    for h in GROUPS:
        file=TMP/f'prior{h}.json'
        if not file.exists():
            t=process_time()
            info=frequencies(practice_rows(h))
            info.update(cpu=process_time()-t,group=h)
            commit_once(file,canonical(info))
        print(file.read_text(),flush=True)
