"""Counterfactual ceiling and calibration. Never imported by the learner."""
import json,sys
import numpy as np
from scan import atlas,canonical,transform,codes
from scan_world import random_rule,build
from lift_audit import equal


def flipped(p):
    d,t,y=p
    return d,tuple(t[i^1] for i in range(4)),y


def signatures(n):
    return len({min(tuple(tuple(v^a for v in transform(tuple(q^a for q in w),p))
                      for w in codes(2,n)) for a in range(2)) for p in atlas()})


def run(obj):
    base=57000000+10000*obj["i"]
    rule=random_rule(base+200)
    actual=[canonical(p) for p in atlas()].index(canonical(rule))
    eq=list(range(len(atlas())))
    counts=[]
    for i in range(4):
        seed=base+1000+i
        _,truth=build(rule,seed,3)
        # Privileged. Same command wiring, removal side, capacity,
        # status, admitting either latent symbol orientation per device.
        eq=[key for key in eq if any(equal(truth,build(p,seed,3)[1])
                       for p in (atlas()[key],flipped(atlas()[key])))]
        assert actual in eq
        counts.append(len(eq))
    h=np.array(obj["learn"])
    # If a survivor is impossible even with infinite samples it would
    # have to be indistinguishable on all four source installations.
    return dict(i=obj["i"],privileged=counts,truth=h[:,actual].tolist(),
                candidates=(h>0).sum(1).tolist(),
                same=canonical(rule)==canonical(random_rule(base+300)),
                top=(h.argmax(axis=1)==actual).astype(int).tolist(),
                head_same=canonical(rule)==canonical((1,(1,1,1,1),(1,0))))


if __name__=="__main__":
    rows=[json.loads(l) for j in range(4) for l in open(f"scan{j}.jsonl")]
    assert len(rows)==32
    result=[run(r) for r in rows]
    print(json.dumps(dict(laws=[signatures(n) for n in range(1,6)],rows=result,
             averages={k:np.mean([q[k] for q in result],axis=0).tolist()
                       for k in result[0] if k!="i"}),separators=(",",":")))
