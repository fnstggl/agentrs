"""Post hoc only. Recover withheld offer types from generator draws for analysis."""
import json
from pathlib import Path
import numpy as np
from summarize import paired

root=Path(__file__).parent


def masks(i):
    rng=np.random.default_rng(9552000+3000*i+2680)
    for j in range(4):
        rng.uniform(-1,1,(152,5))
        rng.permutation(5)
        rng.normal(0,.21,2)
        if j>=2:
            yield set(rng.permutation(48)[:8].tolist())
        rng.choice([-1,1])
        rng.uniform(.7,1.4)
        rng.uniform(-.5,.5)
        rng.normal(0,.03,152)


def summarize():
    b=[json.loads(l) for f in sorted(root.glob('belief_?.jsonl')) for l in f.read_text().splitlines()]
    c=json.loads((root/'belief_cross.json').read_text())['records']
    assert len(b)==len(c)==16
    counts={}
    d=[]
    for i,(block,new) in enumerate(zip(b,c)):
        assert block['i']==new['i']==i
        contrast=[]
        for j,(r,z) in enumerate(zip(block['rows'],new['loss'])):
            contrast.append(r['reopened']-z)
            if j<2:
                continue
            visible=list(masks(i))[j-2]
            key=''.join('1' if r['selected'][k] in visible else '0' for k in ['product','conditional'])
            counts.setdefault(key,[]).append(contrast[-1])
        d.append(np.mean(contrast[:2])-np.mean(contrast[2:]))
    return dict(ordered_flags=['product','conditional'],
                groups={k:dict(n=len(v),mean_product_minus_simulator=float(np.mean(v))) for k,v in counts.items()},
                open_minus_restricted_advantage=paired(np.array(d)))


if __name__=='__main__':
    print(json.dumps(summarize(),indent=1))
