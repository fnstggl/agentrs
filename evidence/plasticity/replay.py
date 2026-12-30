import json,numpy as np
from lessons import schedule,problem
from verify import load
w=np.array(json.load(open('prior.json'))['weights'])
for r in load():
    seed=r['id']+178491
    x,y,g,draws=problem(seed)
    assert g.tolist()==r['target'] and draws==r['draws']
    _,log,bill=schedule(x,y,seed+31000,w)
    assert log==r['arms']['online']['log'] and bill==r['arms']['online']['bill']
print('64 regenerated histories match targets, every retained winner, per-step fit summaries and work')
