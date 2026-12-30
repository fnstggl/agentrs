from lab.refine import run
from lab.stream_trial import sample
import json,sys
for seed in range(27001,27005):
 for kind in ('nest','escape','keep','relabel'):
    b,d,ask=sample(seed,kind)
    g,data,ev,bill=run(b,d,ask,seed)
    print(json.dumps(dict(seed=seed,kind=kind,g=g,data=data,events=ev,bill=bill)),flush=True)
