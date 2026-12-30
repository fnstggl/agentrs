"""Exploratory software task. Exact grading is separate."""
import sys,json
from pathlib import Path
from time import process_time_ns
from .worlds.edit_window import device
from .distinctions import History,run,propose
from .stream_session import randoms,deploy
from .stream_batch import solve
from .meter import library

KINDS=('overwrite','insert','erase','keep','relabel')

def trial(seed,k):
    setup,ask=device(seed,k)
    d=[(w,ask(w)) for w in setup]
    start=process_time_ns()
    active=run(d,ask,seed)
    used=process_time_ns()-start
    old=run(d,ask,seed,blind=True)
    shown=active['data']
    assert len(shown)==16
    rows=shown+[(w,ask(w)) for w in randoms(f'window/{seed}/later',16,12)]
    graph=active['graph']
    cut=[r[:] for r in graph]
    if active['edge']:
        i,a,u,v=active['edge']
        cut[i][a]=v
    models={'live':graph,'cut':cut,'blocked':old['graph']}
    bills=dict(live=dict(active['bill'],cpu_ns=used),blocked=old['bill'])
    for n in (16,32):
        start=process_time_ns()
        h=History()
        for w,y in rows[:n]:h.learn(w,y)
        panel=propose(h,f'continuations/{seed}/8')
        name='rebuild'+str(n)
        models[name]=panel[0][0]
        bills[name]=dict(h.bill,cpu_ns=process_time_ns()-start)
        if n==16:
            assert panel==active['finalists']
            assert len(h.witnesses())==len(active['witnesses'])
        for label,solver in [('merge',lambda x:solve(dict(graph=[[0]*4],labels=[x[0][1][0]]),x,seed)),('library',library)]:
            name=label+str(n)
            models[name],bills[name]=solver(rows[:n])
    return dict(seed=seed,kind=k,active=active,blocked=old,rows=rows,models=models,bills=bills,
                extra=deploy(graph,rows))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    folder=Path(sys.argv[1])
    with (folder/'window.jsonl').open('x') as f:
        for seed in range(81001,81009):
            for k in KINDS:
                print(json.dumps(trial(seed,k),separators=(',',':')),file=f,flush=True)
