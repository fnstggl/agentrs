"""G2 development only. No private or external data."""
from pathlib import Path
import json,sys
from random import Random
from time import process_time_ns
from collections import Counter
from .spool import (interact,refit,flatten,compile_graph,start,batch,generate,
                    rank,forecast,fit_all,incumbent,digest)
from .spool_screen import learn,device,trace,randoms
from .stream_batch import solve as merge
from .stream_library import solve as fixed
from .workflow_blind import coverage
from .spool_library import solve as small

KINDS=('short','long','splice','keep','relabel')

def fixed_reader(d,weights,seed):
    # Disable retention at every step on the actual recipient trajectory.
    # With no feedback-dependent memory, the last fresh proposals suffice.
    return batch(d,weights,f'{seed}/8',160,14)

def substitute(m,source):
    row=list(m[0])
    for a,v in enumerate(row):
        if v>=1:
            row[a]=source[0][a]
            return (tuple(row),)+m[1:],(0,a,v,row[a])
    return m,None

def run(seed,h,k,p):
    b,t,ws=device(seed,k)
    def ask(w):return trace(t,w)
    first=[(x,ask(x)) for x in ws]
    weights,root=start(first)
    fallback=incumbent(root)
    live=interact(first,ask,p,seed)
    d=live['data']
    z=live['winner']
    assert len(d)==16 and (not live['finalists'] or fit_all(z,d,weights))
    # Graph is frozen here. No follow-up labels released until later.
    cut,edge=substitute(z,fallback)
    structures={'live':z,'source':fallback,'cut':cut,
                'random':Random(seed).choice(live['finalists'] or [fallback])}
    bills={'live':live['bill']}
    structures['drop'],bills['drop']=fixed_reader(d,p,seed)
    for a,method in [('restart','depth'),('unrestricted','free'),('original','original')]:
        structures[a],bills[a]=batch(d,p,f'solve/{seed}',method=method)
    structures['naive'],bills['naive']=batch(d,Counter(),f'solve/{seed}')
    structures["small"],bills["small"]=small(d)
    tables={}
    for a,fn in [('library',lambda:fixed(b,d)),('merge',lambda:merge(b,d,seed))]:
        tables[a],bills[a]=fn()
    # First eight and first four purchases remain. Replay the latter four.
    alt=d[:12]+d[8:12]
    structures['repeat'],bills['repeat']=batch(alt,p,f'solve/{seed}')
    structures['freeze'],bills['freeze']=batch(d[:12],p,f'solve/{seed}')
    more={}
    for a,w in [('blind',coverage()),('uniform',randoms(f'blind/{seed}',8,10))]:
        rows=first+[(tuple(word),ask(word)) for word in w]
        structures[a],bills[a]=batch(rows,p,f'solve/{seed}')
        more[a]=rows[8:]
    # Replay all steps without making an environment call.
    it=iter(d[8:])
    def saved(w):
        old,y=next(it)
        assert old==w
        return y
    replay=interact(first,saved,p,seed)
    assert next(it,None) is None and replay['winner']==z and live['events']==replay['events']
    bills['replay']=replay['bill']
    # Cross with just the winning prior erased. Ranking includes the same
    # set of finalists, so this does not remove any acquisition effects.
    structures['rerank']=rank(live['finalists'],Counter(),Counter())[0] if live['finalists'] else fallback
    stamp=digest(structures)
    paid=live.pop('data')
    late=[(w,ask(w)) for w in randoms(f'followup/{seed}',16,12)]
    assert digest(structures)==stamp
    later={}
    for a in ('depth','free'):
        later[a],bills[a+'32']=batch(paid+late,p,f'solve/{seed}',method=a)
    programs={str(n):compile_graph(z,refit(z,(paid+late)[:n])) for n in (16,32)}
    return dict(kind=k,seed=seed,data=paid+late,extra=more,live=live,graphs=structures,
                late=later,edge=edge,bills=bills,flat_tables=tables,programs=programs)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    path,h=Path(sys.argv[1]),int(sys.argv[2])
    p,info=learn(h)
    with (path/f'run{h}.jsonl').open('x') as f:
        print(json.dumps(info),file=f,flush=True)
        for j in range(4):
            for k in KINDS:
                t=process_time_ns()
                z=run(61000000+100*h+j,h,k,p)
                z['cpu_ns']=process_time_ns()-t
                print(json.dumps(z,separators=(',',':')),file=f,flush=True)
