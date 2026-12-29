"""Descriptive paired comparisons on the already inspected panel."""
import json
from pathlib import Path
import numpy as np
from polarity_read import load

rows = load()
x = [json.loads(s) for j in range(24) for s in Path(f'polrival_{j}.jsonl').read_text().splitlines()]
assert [r['id'] for r in rows] == [r['id'] for r in x]
rng = np.random.default_rng(737)
sample = np.hstack([rng.choice(np.arange(k,96,4),(10000,24)) for k in range(4)])
def measure(a,b):
    d=a-b
    return dict(mean=float(a.mean()),by_type=a.reshape(-1,4).mean(0).tolist(),
                advantage_for_locked=float(d.mean()),interval=np.percentile(d[sample].mean(1),[2.5,97.5]).tolist(),
                wins_for_locked=int((d>1e-10).sum()),losses_for_locked=int((d< -1e-10).sum()))
out={}
for name in ['pca16','pca32','pca64','sparse']:
    raw=np.array([r[name] for r in x])
    out[name]={n:measure(raw[:,i],np.array([r['arms']['ownSelect'][n] for r in rows])) for i,n in enumerate(['16','32'])}
    out[name]['orientation_free']=float(raw[:,2].mean())
for name in ['oracleWire','oracleFine','originalFine','liveFine']:
    out[name]=measure(np.array([r[name] for r in x]),np.array([r['arms']['active']['32'] for r in rows]))
out['seconds_all_diagnostics_sum']=sum(r['ms'] for r in x)/1000
print(json.dumps(out,indent=1))
