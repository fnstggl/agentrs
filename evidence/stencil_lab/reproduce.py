"""Integrity replay of the shared eight-image state, not an effect comparison."""
from .tryjoin import weights
from .audit import inputs,require
from .join import solve
from .fit import canonical
import numpy as np
import json,sys

def verify_prefix(row,net):
    X=inputs(row['seed'],0)[:128].astype(np.uint8)
    y=np.array([(row['responses']>>j)&1 for j in range(128)],dtype=np.uint8)
    g,b=solve(X,y,net,starts=2,dojoin=False)
    record=row['search']['prefix']
    require(json.loads(json.dumps(g))==record['graph'])
    for k,v in b.items():
        if k not in ('cpu_ns','total_ns'):
            require(json.loads(json.dumps(v))==record['bill'][k])
    # All eligible early starts occupying their declared slot must really
    # be preserved at design, including on the replayed-evidence path.
    kept=[g for g in b['front'] if g][:2]
    checked=0
    for name in ('lock','repeat'):
        for i,(start,_,_,_) in enumerate(row['search'][name]['bill']['attempts']):
            k=2+(i%2)
            choices=[q for q in kept if len(q)==k]
            if i//2<len(choices):
                require(canonical(start)==choices[i//2])
                checked+=1
    return checked

if __name__=='__main__':
    net=weights()
    with open(sys.argv[1]) as f:
        next(f)
        rows=list(map(json.loads,f))
    require(len(rows)==64)
    print(json.dumps(dict(prefixes=len(rows),verified_warm_starts=sum(verify_prefix(r,net) for r in rows))))
