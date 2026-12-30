"""Post-hoc falsifier. Never look at this recipient's replies to choose a probe."""
import json
from .within import KINDS,samples,answer,infer,compare,emit,ZERO

def fixed():
    # Exercise all letters under extreme contexts, then wait two steps
    # for any reaction. No law conditional or privileged control.
    actions=[v for j in range(8) for lead in ((7,7),(0,0)) for v in [*lead,j,0,0,0]]
    return [actions[i:i+24] for i in range(0,len(actions),24)]

def one(seed,w):
    data=list(samples(seed,w,12,24))+[(p,answer(p,w)) for p in fixed()]
    m,c=infer(data,[6],8,cap=2)
    return dict(seed=seed,w=w,work=dict(c),witness=compare(emit(m or ZERO),w)[0])

if __name__=='__main__':
    for s in range(572080,572096):
        for w in KINDS:print(json.dumps(one(s,w)),flush=True)
