from pathlib import Path
import json,sys
from .worlds.edit_window import device
from .distinction_trial import KINDS
from .distinctions import History,propose
from .edge_challenge import run
from .stream_session import randoms,deploy
from .stream_batch import solve
from .meter import library

def trial(seed,k):
    setup,ask=device(seed,k)
    d=[(w,ask(w)) for w in setup]
    arms={a:run(d,ask,seed,a) for a in ['challenge','matched','cheap']}
    later=[(w,ask(w)) for w in randoms(f'window/{seed}/later',16,12)]
    for z in arms.values():
        g=z['graphs']['live']
        z['late']=deploy(g,z['data']+later)
    t=arms['challenge']
    bills={}
    for n in (16,32):
        rows=(t['data']+later)[:n]
        h=History()
        for w,y in rows:h.learn(w,y)
        name='rebuild'+str(n)
        t['graphs'][name]=propose(h,f'continuations/{seed}/8')[0][0]
        if n==16:assert t['graphs'][name]==t['graphs']['live']
        bills[name]=dict(h.bill)
        for label,solver in [('merge',lambda x:solve(dict(graph=[[0]*4],labels=[x[0][1][0]]),x,seed)),('library',library)]:
            name=label+str(n)
            t['graphs'][name],bills[name]=solver(rows)
    return dict(seed=seed,kind=k,arms=arms,later=later,bills=bills)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    folder=Path(sys.argv[1])
    with (folder/'edges.jsonl').open('x') as f:
        for seed in range(82001,82009):
            for k in KINDS:
                print(json.dumps(trial(seed,k),separators=(',',':')),file=f,flush=True)
