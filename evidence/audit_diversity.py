"""Check the locked paired comparison. Run from anywhere with NumPy."""
from pathlib import Path
import json
import numpy as np

def read(records):
    if [h["i"] for h in records] != list(range(97900,97948)):
        raise ValueError("expected 48 ordered, distinct histories")
    costs=dict(first=2304,repeated=9216,same=9216,pooled=2304,scale=9216,different=9216)
    for h in records:
        if len(h["tests"])!=3 or any({k:v["fits"] for k,v in w.items()}!=costs for w in h["tests"]):
            raise ValueError("incomplete worlds or unequal fit budgets")
    data={k:np.array([[w[k]["rows"] for w in h["tests"]] for h in records]) for k in costs}
    for x in data.values():
        if x.shape!=(48,3,3) or not np.isfinite(x).all() or (x<0).any():
            raise ValueError("invalid loss")
    ix=np.random.default_rng(31207).integers(48,size=(10000,48))
    def compare(a,b):
        gap=data[a]-data[b]
        d=gap[:,:,1].mean(1)
        lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
        omit=np.sort(d)[:-1].mean()
        return dict(gap=d.mean(),lo=lo,hi=hi,wins=int((d>0).sum()),omit=omit,
                    by_shape=gap[:,:,1].mean(0).tolist(),passed=bool(lo>0 and omit>0))
    pairs=[(a,'different') for a in ['same','scale','pooled','first','repeated']]
    pairs.extend((a,b) for a in ['first','repeated'] for b in ['same','pooled'])
    tests={a+' minus '+b:compare(a,b) for a,b in pairs}
    return dict(loss={k:v.mean((0,1)).tolist() for k,v in data.items()},tests=tests,
                diversity=all(tests[a+' minus different']['passed'] for a in ['same','pooled','scale']),
                ms=sum(h['ms'] for h in records),practice_fits=sum(costs.values())*48*3)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    rows=[json.loads(line) for k in range(3) for line in (root/f'diversity_{k}.jsonl').read_text().splitlines()]
    print(json.dumps(read(rows),indent=2))
