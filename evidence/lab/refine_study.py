"""New lineage and controls. Labels never enter choice except by a paid observation."""
import json,sys,resource
from pathlib import Path
from collections import Counter
from time import process_time_ns
from . import refine as learner
from .stream_session import build,deploy,fit,predict,randoms,cold,run,train
from .stream_trial import sample
from .stream_library import solve as bank
from .stream_batch import solve as merge
from .stream_panel import budget_restart
from .stream_verify import _score,_verify_export,_verify_cut
from .run import digest
from .worlds.stream_external import device as terminal
from .worlds.stream_edit import device

KINDS=('nest','escape','keep','relabel','terminal')
SIZE=8

def study(seed,kind,live,blind):
    if kind=='terminal':
        b,h,words=terminal(seed)
        def ask(w):
            return predict((h['graph'],h['labels']),w)
        d=[(w,ask(w)) for w in words]
    else:
        b,d,ask=sample(seed,kind)
    work={}
    g,data,events,work['active']=learner.run(b,d,ask,seed)
    tokens,graphs,edge=build(b,g,data)
    graphs['source']=b['graph']
    graphs['rebuild'],work['rebuild']=learner.infer(b,data)
    assert graphs['rebuild']==g
    graphs['wide'],work['wide']=cold(b,data,seed,'diverse',128)
    graphs['merge'],work['merge']=merge(b,data,seed)
    graphs['library'],work['library']=bank(b,data)
    graphs['timed'],work['timed']=budget_restart(b,data,seed,work['active']['cpu_ns'])
    buyers={}
    for name in ('random','split_only','old','blind','fixed'):
        if name in ('random','split_only'):
            other,rows,ev,bill=learner.run(b,d,ask,seed,name)
        else:
            other,rows,bill,ev,_=run(b,d,ask,seed,blind if name=='blind' else live,
                                    'live' if name=='old' else name)
        x,work['refine_'+name]=learner.infer(b,rows)
        if name in ('random','split_only'):
            assert x==other
        buyers[name]=dict(g=other,reconstructed=x,extra=rows[8:],events=digest(ev),bill=bill)
    stamp=digest(graphs)
    programs={'16':deploy(g,data)}
    more=[(w,ask(w)) for w in randoms('post/'+str(seed),16,12)]
    rows=data+more
    programs['32']=deploy(g,rows)
    late={}
    late['batch32'],work['batch32']=cold(b,rows,seed,'diverse',128)
    late['refine32'],work['refine32']=learner.infer(b,rows)
    assert stamp==digest(graphs)
    return dict(seed=seed,kind=kind,graphs=graphs,edge=edge,data=rows,programs=programs,
          buyers=buyers,events=events,tokens=tokens,work=work,late=late)


def paths(h):
    for j in range(SIZE):
        for kind in KINDS:
            yield 22000000+100*h+j,kind


def run_history(h,path):
    start=process_time_ns()
    def practice():
        return (sample(21000000+h*100+i,'practice') for i in range(16))
    live=train(practice())
    blind=train(practice(),True)
    with path.open('x') as f:
        def put(r):
            print(json.dumps(r,separators=(',',':')),file=f,flush=True)
        put(dict(history=h,live=live,blind=blind))
        for seed,kind in paths(h):
            r=study(seed,kind,live['weights'],blind['weights'])
            q=digest([r['data'][:8],r['data'][8][0],r['events'][0]['forecasts']])
            if kind=='nest':
                start_pair=q
            if kind in ('escape','keep'):
                assert q==start_pair
            put(r)
        put(dict(history=h,cpu_ns=process_time_ns()-start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    run_history(int(sys.argv[1]),Path(sys.argv[2]))
