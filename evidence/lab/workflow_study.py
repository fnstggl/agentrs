"""Development only. Each branch exports one graph before follow-up labels."""
import json,sys
from pathlib import Path
from collections import Counter
from random import Random
from time import process_time_ns
from .worlds.workflow import device,catalog
from .workflow import session,Prior,memory,calibrate,alternative,constrained,export,recover,consistent_source,extend,ROOT,encode
from .workflow_pilot import practice
from .stream_session import build,deploy,randoms
from .stream_verify import _fit,_score,_verify_export,_verify_cut
from .stream_crosscheck import count
from .stream_library import solve as library
from .stream_batch import solve as merge
from .run import digest
from test_stream_edit import trace

KINDS=('loop','branch','foreign','keep','relabel')
def restart(b,data,p,mode):
    start=process_time_ns()
    work=Counter()
    if mode=='constraint':
        g=constrained(b,data,p,work)
        if not g:
            work['fallback']+=1
            g=alternative(b,data,p,work,384)
    elif mode=='wide':
        g=alternative(b,data,p,work,384)
    else:
        # Start with nothing, rebuild from the entire record. No buyer calls.
        pool=[(ROOT,0.)]
        for i,r in enumerate(data):
            pool=extend(pool,[encode(b,r)],p,work,96) if pool else []
            if not pool and i>=8:
                work['reopen']+=1
                pool=recover(b,data[:i+1],p,work,384,'diverse')
        g=b['graph'] if consistent_source(b,data) else export(b,pool,p)
        if not pool and not consistent_source(b,data):
            work['rescue']+=1
            g=constrained(b,data,p,work) or g
    work['cpu_ns']=process_time_ns()-start
    return g,dict(work)

def row(seed,k,h,priors):
    b,t,ws=device(seed,k,catalog(h)[int(k=='foreign')])
    def ask(w):return trace(t,w)
    first=[(w,ask(w)) for w in ws]
    base=calibrate(b,first)
    p=priors['joint']
    pool=[]
    live=session(b,first,ask,p,seed,archive=pool)
    d=live['data']
    tokens,graphs,edge=build(b,live['graph'],d)
    graphs['source']=b['graph']
    bills={'live':live['bill']}
    for a in ('fresh','wide','constraint','independent','uniform'):
        graphs[a],bills[a]=restart(base,d,priors.get(a,p),a)
    assert graphs['fresh']==graphs['live']
    graphs['library'],bills['library']=library(base,d)
    graphs['merge'],bills['merge']=merge(base,d,seed)
    # Uniform seed among the same surviving proposals. Actual paid labels unchanged.
    work=Counter()
    graphs['random_graph']=export(base,[Random(seed).choice(pool)] if pool else [],p)
    bills["random_graph"]=dict(live["bill"],survivors=len(pool))
    other={}
    for a in ('cut','random','independent'):
        r=session(b,first,ask,priors.get(a,p),seed,a)
        bills['buyer_'+a]=r.pop('bill')
        r['extra']=r.pop('data')[8:]
        other['buyer_'+a]=r
    stamp=digest(graphs)
    programs={'16':deploy(graphs['live'],d)}
    d=d+[(w,ask(w)) for w in randoms(f'wf-late/{seed}',16,12)]
    programs['32']=deploy(graphs['live'],d)
    late={}
    for a in ('fresh','wide','constraint'):
        late[a+'32'],bills[a+'32']=restart(base,d,p,a)
    assert digest(graphs)==stamp
    return dict(seed=seed,kind=k,data=d,snapshot=live['snapshot'],events=live['events'],
                best=live['best'],graphs=graphs,tokens=tokens,edge=edge,programs=programs,
                other=other,late=late,bills=bills)

def train(h):
    t0=process_time_ns()
    m=memory(practice(h,51000000+100*h))
    priors={a:Prior(m,a) for a in ('joint','uniform','independent')}
    return priors,dict(history=h,counts=m,words=144,commands=288,cpu_ns=process_time_ns()-t0)

if __name__=='__main__':
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    with (root/f'wf{h}.jsonl').open('x') as f:
        p,record=train(h)
        print(json.dumps(record),file=f,flush=True)
        for i in range(8):
            for k in KINDS:
                t0=process_time_ns()
                r=row(52000000+100*h+i,k,h,p)
                r['cpu_ns']=process_time_ns()-t0
                print(json.dumps(r,separators=(',',':')),file=f,flush=True)
