"""Fresh within-D experiments. No use of a target in synthesis or mapping."""
import json,sys
from time import process_time_ns
from collections import Counter
from pathlib import Path
from .worlds.stream_external import device as terminal
from .worlds.stream_transfer import device as remapping
from .stream_session import build,deploy,randoms,cold,fit
from .stream_verify import _verify_export,_verify_cut,_score,_fit
from .stream_crosscheck import count
from .stream_library import solve as bank
from .context_graph import run,cold as fresh
from .propose import apply
from .run import digest
from test_stream_edit import trace


def align(base,t,prefix):
    # Number ordinary states by their commissioning paths. Hidden IDs are absent.
    ids={0:0}
    for w,_ in prefix:
        x=y=0
        for a in w:
            x,y=base['graph'][x][a],t[y][a]
            assert ids.setdefault(x,y)==y
    assert sorted(ids)==[0,1,2] and len(set(ids.values()))==3
    order=[ids[x] for x in range(3)]
    for i in order:
        for v in t[i]:
            if v not in order:
                order.append(v)
    assert len(order)==len(t)
    return [[order.index(v) for v in t[i]] for i in order]


def trial(seed,name):
    start=process_time_ns()
    base,t,W=(terminal if name=='terminal' else remapping)(seed)
    def ask(w):
        return trace(t,w)
    prefix=[(w,ask(w)) for w in W]
    live,data,events,stats,hyp=run(base,prefix,ask,seed)
    costs={'live':stats}
    raw,costs['fresh'],_=fresh(base,data)
    assert raw==live
    g=align(base,live,prefix)
    tokens,graphs,edge=build(base,g,data)
    graphs['source']=base['graph']
    graphs['fresh']=raw
    graphs['no_prior'],costs['no_prior'],_=fresh(base,data,False)
    graphs['library'],costs['library']=bank(base,data)
    graphs['wide'],costs['wide']=cold(base,data,seed,'diverse',128)
    other={}
    for mode in ('no_reuse','random'):
        alt,d,ev,costs[mode],h=run(base,prefix,ask,seed,mode)
        other[mode]=dict(graph=alt,extra=d[8:],events=ev,hyp=h)
    stamp=digest(graphs)
    programs={'16':deploy(g,data)}
    data=data+[(w,ask(w)) for w in randoms(f'context-post/{seed}',16,12)]
    programs['32']=deploy(g,data)
    late={}
    late['wide32'],costs['wide32']=cold(base,data,seed,'diverse',128)
    late['fresh32'],costs['fresh32'],h32=fresh(base,data)
    assert stamp==digest(graphs)
    return dict(seed=seed,kind=name,data=data,graphs=graphs,tokens=tokens,edge=edge,
                late=late,events=events,other=other,programs=programs,hyp=hyp,hyp32=h32,
                costs=costs,cpu_ns=process_time_ns()-start)


def grade(r):
    base,t,W=(terminal if r['kind']=='terminal' else remapping)(r['seed'])
    data=r['data']
    assert len(data)==32 and [tuple(w) for w,y in data[:8]]==W
    assert [len(w) for w,y in data]==[6]*8+[10]*8+[12]*16
    assert all(trace(t,x)==y for x,y in data)
    out={}
    def measure(name,g,d,ns=(16,32)):
        out[name]={}
        for n in ns:
            y=_fit(g,d[:n])
            z=count(g,d[:n],t)
            assert _score(g,y,t)==z[:2]
            out[name][str(n)]=z
    for j,e in enumerate(r['events']):
        assert e['prior']==digest(data[:8+j])
    m=base
    for tok in r['tokens']:
        m=apply(m,tok)
    assert m['graph']==r['graphs']['live']
    _verify_cut(r['graphs'],r['edge'])
    for n in (16,32):
        g=m['graph']
        _verify_export(r['programs'][str(n)],g,_fit(g,data[:n]),[w for w,y in data],True)
    measure('prefix',base['graph'],data,(8,))
    for name,g in r['graphs'].items():
        measure(name,g,data)
    for name,g in r['late'].items():
        measure(name,g,data,(32,))
    for mode,a in r['other'].items():
        d=data[:8]+a['extra']+data[16:]
        assert len(d)==32 and all(len(x)==10 and trace(t,x)==y for x,y in a['extra'])
        measure(mode,a['graph'],d)
    assert out['live']==out['restored']==out['fresh']
    return dict(seed=r['seed'],kind=r['kind'],scores=out,required=len(t['graph']))


if __name__=='__main__':
    folder,h=Path(sys.argv[1]),int(sys.argv[2])
    with (folder/f'ctx{h}.jsonl').open('x') as f,(folder/f'eval{h}.jsonl').open('x') as g:
        for i in range(8):
            for k in ('terminal','remapping'):
                s=json.dumps(trial(31000000+100*h+i,k),separators=(',',':'))
                print(s,file=f,flush=True)
                print(json.dumps(grade(json.loads(s)),separators=(',',':')),file=g,flush=True)
