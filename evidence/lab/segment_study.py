"""Locked comparison for the last context experiment. No device-specific policy paths."""
import json,sys
from pathlib import Path
from time import process_time_ns
from .context_study import terminal,remapping,trace,align,build,deploy,digest,randoms,cold,grade,bank
from .context_graph import run as old_run,cold as old_cold
from .segmented import run,cold as fresh

def trial(seed,name):
    start=process_time_ns()
    base,t,W=(terminal if name=='terminal' else remapping)(seed)
    def ask(w):
        return trace(t,w)
    prefix=[(w,ask(w)) for w in W]
    live,data,events,stats,hyp=run(base,prefix,ask,seed)
    costs={'live':stats}
    raw,hy,costs['fresh']=fresh(base,data)
    assert raw==live and hy==hyp
    g=align(base,live,prefix)
    tokens,graphs,edge=build(base,g,data)
    graphs['source']=base['graph']
    graphs['fresh']=raw
    for a in ('no_prior','clock','separate'):
        graphs[a],_,costs[a]=fresh(base,data,a)
    graphs['original'],costs['original'],_=old_cold(base,data)
    graphs['library'],costs['library']=bank(base,data)
    graphs['wide'],costs['wide']=cold(base,data,seed,'diverse',128)
    other={}
    for mode in ('old','random'):
        alt,d,ev,costs[mode],h=(old_run(base,prefix,ask,seed) if mode=='old' else
                               run(base,prefix,ask,seed,'random'))
        other[mode]=dict(graph=alt,extra=d[8:],events=ev,hyp=h)
        if mode=='old':
            alt2,hy2,costs['old_new']=fresh(base,d)
            other['old_new']=dict(graph=alt2,extra=d[8:],events=[],hyp=hy2)
    stamp=digest(graphs)
    programs={'16':deploy(g,data)}
    data=data+[(w,ask(w)) for w in randoms(f'context-post/{seed}',16,12)]
    programs['32']=deploy(g,data)
    late={}
    late['wide32'],costs['wide32']=cold(base,data,seed,'diverse',128)
    late['fresh32'],h32,costs['fresh32']=fresh(base,data)
    assert stamp==digest(graphs)
    return dict(seed=seed,kind=name,data=data,graphs=graphs,tokens=tokens,edge=edge,
                late=late,events=events,other=other,programs=programs,hyp=hyp,hyp32=h32,
                costs=costs,cpu_ns=process_time_ns()-start)

if __name__=='__main__':
    folder,h=Path(sys.argv[1]),int(sys.argv[2])
    with (folder/f'seg{h}.jsonl').open('x') as f,(folder/f'score{h}.jsonl').open('x') as g:
        for i in range(8):
            for k in ('terminal','remapping'):
                s=json.dumps(trial(41000000+100*h+i,k),separators=(',',':'))
                print(s,file=f,flush=True)
                print(json.dumps(grade(json.loads(s)),separators=(',',':')),file=g,flush=True)
