"""Final buffer study. Only the proposal set for purchases changes."""
from functools import partial
from pathlib import Path
from time import process_time_ns
from .spool_study import (KINDS,device,trace,learn,randoms,interact,batch,
    refit,compile_graph,substitute,incumbent,start,digest,small)
from .spool_probe import synthesize
from .spool import ask
import sys,json

ARMS=('random','target','shuffle','drop')
def policy(first,reply,p,seed,a):
    return interact(first,reply,p,seed,retain=a!='drop',
                    buyer=partial(synthesize,mode='target' if a=='drop' else a))

def trial(h,i,k,p):
    seed=62400000+100*h+i
    b,t,w=device(seed,k)
    def reply(x):return trace(t,x)
    first=[(x,reply(x)) for x in w]
    shared=incumbent(start(first)[1])
    arms={}
    for a in ARMS:
        q=policy(first,reply,p,seed,a)
        d=q['data']
        cold,bill=batch(d,p,f'solve/{seed}')
        q.update(cold=cold,cold_cost=bill,labels16=refit(q['winner'],d))
        arms[a]=q
    stamp=digest(arms)
    late=[(x,reply(x)) for x in randoms(f'followup/{seed}',16,12)]
    assert stamp==digest(arms)
    q=arms['target']
    d=q['data']+late
    g=q['winner']
    cut,edge=substitute(g,shared)
    full,cost=batch(d,p,f'solve/{seed}')
    library,bill=small(d[:16])
    return dict(kind=k,seed=seed,arms=arms,late=late,source=shared,cut=cut,edge=edge,
                full=full,cost32=cost,library=library,library_cost=bill,
                programs={str(n):compile_graph(g,refit(g,d[:n])) for n in (16,32)})
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    p,info=learn(h)
    with (root/f'probe{h}.jsonl').open('x') as f:
        print(json.dumps(info),file=f,flush=True)
        for j in range(4):
            for k in KINDS:
                t=process_time_ns()
                r=trial(h,j,k,p)
                r['cpu_ns']=process_time_ns()-t
                print(json.dumps(r,separators=(',',':')),file=f,flush=True)
