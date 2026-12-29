"""Posthoc comparison using the original paired resampling units."""
import json
from pathlib import Path
import numpy as np

rows=[json.loads(line) for j in range(24) for line in Path(f'polopen_{j}.jsonl').read_text().splitlines()]
assert [r['id'] for r in rows]==list(range(9100,9196))
rng=np.random.default_rng(737)
sample=np.hstack([rng.choice(np.arange(k,96,4),(10000,24)) for k in range(4)])
out={}
for suffix in ['', 'Away']:
    ref=np.array([r['revised'+suffix][:2] for r in rows])
    for name in ['revised','old','pool','reask','fixed']:
        x=np.array([r[name+suffix] for r in rows])
        gain=ref-x[:,:2]
        out[name+suffix]=dict(loss=x[:,:2].mean(0).tolist(),selected_old=int(x[:,2].sum()),
             accept=int((x[:,3]>0).sum()),gain=gain.mean(0).tolist(),
             bounds=np.percentile(gain[sample].mean(1),[2.5,97.5],axis=0).T.tolist(),
             drop_best=((gain.sum(0)-gain.max(0))/95).tolist())
out["seconds_sum"]=sum(r['ms'] for r in rows)/1000
print(json.dumps(out,indent=1))
