"""Public host. Check the graph before releasing more evidence."""
import json,sys
from .worlds.stream_edit import device,commissioning
from .stream_session import train,randoms,run,cold,build,deploy,WIDTH
from .stream_verify import audit
from .stream_batch import solve as merge
from .run import digest

def sample(seed,kind):
    base,m=device(seed,kind)
    def ask(w):
        s=0
        l=[m['labels'][s]]
        for x in w:
            s=m['graph'][s][x]
            l.append(m['labels'][s])
        return l
    return base,[(w,ask(w)) for w in commissioning(seed)],ask

def practice(key):
    return train(sample(8000000+key*100+j,'practice') for j in range(16))

def trial(seed,kind,weights,library=False):
    b,d,q=sample(seed,kind)
    g,rows,c,events,winner=run(b,d,q,seed,weights)
    tokens,graphs,edge=build(b,g,rows)
    bills={'live':c}
    for name,mode,width in [('chronological','stream',WIDTH),('batch','diverse',WIDTH),
                     ('shuffle','shuffle',WIDTH),('wide','diverse',WIDTH*4)]:
        graphs[name],bills[name]=cold(b,rows,seed,mode,width)
    assert graphs['chronological']==g
    graphs['merge'],bills['merge']=merge(b,rows,seed)
    graphs['source']=b['graph']
    if library:
        from .stream_library import solve
        graphs['library'],bills['library']=solve(b,rows)
    programs={'16':deploy(g,rows)}
    lock=digest(graphs)
    data=rows+[(w,q(w)) for w in randoms(f'late/{seed}',16,12)]
    programs['32']=deploy(g,data)
    late={}
    late['batch32'],bills['batch32']=cold(b,data,seed,'diverse',WIDTH*4)
    late['merge32'],bills['merge32']=merge(b,data,seed)
    assert lock==digest(graphs)
    return dict(seed=seed,kind=kind,data=data,graphs=graphs,late=late,bill=bills,edge=edge,
            programs=programs,tokens=tokens,winner=winner,events=events)

if __name__=='__main__':
    trainlog=practice(2)
    with open(sys.argv[1],'x') as out:
        print(json.dumps(trainlog),file=out,flush=True)
        for k in range(10101,10109):
            for kind in ('escape','nest','keep','relabel'):
                r=trial(k,kind,trainlog['weights'])
                r['score']=audit(json.loads(json.dumps(r)),clean=False)
                print(json.dumps(r,separators=(',',':')),file=out,flush=True)
