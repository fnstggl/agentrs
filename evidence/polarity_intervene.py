import json
from pathlib import Path
import numpy as np
from polarity_read import load

def read(prefix):
    return [json.loads(s) for j in range(24) for s in Path(f'{prefix}_{j}.jsonl').read_text().splitlines()]
x=read('polprobe')
base=load()
old=read('polopen')
assert [v['id'] for v in x]==[v['id'] for v in base]==[v['id'] for v in old]==list(range(9100,9196))
rng=np.random.default_rng(737)
sample=np.hstack([rng.choice(np.arange(k,96,4),(10000,24)) for k in range(4)])
out={'seconds_sum':sum(v['ms'] for v in x)/1000,
     'gap_over_point_one':sum(v['probe']['gap']>.1 for v in x)}
controls={k:np.array([v[k][:2] for v in old]) for k in ['revised','pool','fixed']}
controls['random']=np.array([v['random'][:2] for v in x])
for name in ['direct','either','random']:
    score=np.array([v[name][:2] for v in x])
    z=out[name]={'mse':score.mean(0).tolist(),'comparisons':{}}
    for k,a in controls.items():
        d=a-score
        z['comparisons'][k]=dict(gain=d.mean(0).tolist(),
            bounds=np.percentile(d[sample].mean(1),[2.5,97.5],axis=0).T.tolist(),
            without_9102=np.delete(d,2,axis=0).mean(0).tolist(),
            wins=(d>1e-10).sum(0).tolist(),losses=(d< -1e-10).sum(0).tolist())
print(json.dumps(out,indent=1))
