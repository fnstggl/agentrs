"""Public development tasks. No held-out questions in the trial writer."""
import json,sys
from pathlib import Path
from random import Random
from time import process_time_ns
from .meter_pilot import practice,instrument,setup,words
from .meter import (RAW,BASE,choose_code,align,live,reader,digest,simple,library,
                    product,price)
from .stream_batch import solve as merge
from .stream_session import build,deploy
from .workflow_blind import coverage

KINDS=('csv','lines','runs','keep','relabel')
def prep(h):
    t,m=practice(h,'practice')
    u,v=practice(h,'unrelated')
    return t,u,dict(history=h,learned=m,unrelated=v)

def row(h,j,k,p,u):
    seed=66300000+h*100+j
    ask=instrument(h,seed,k)
    first=[(w,ask(w)) for w in setup(seed)]
    # Choose from current evidence before any active testing.
    table=choose_code(first,p)
    a=live(first,ask,table,seed)
    d=a.pop('data')
    assert len(d)==16
    it=iter(d[8:])
    def replay(w):
        x,y=next(it)
        assert x==w
        return y
    copy=live(first,replay,table,seed)
    assert next(it,None) is None and copy['graph']==a['graph'] and copy['events']==a['events']
    # A one-state initial program contains no privileged alphabet decoder.
    tokens,g,edge=build(dict(graph=[[0]*4],labels=[0]),a['graph'],d)
    costs=dict(live=a['bill'],replay=copy['bill'])
    codes=dict(active=table,prior=p,raw=RAW,wrong=u,local=align([d])[0],
               scratch=simple(d),other=choose_code(first,u))
    archive={a:[] for a in codes}
    def read(key,data,t):
        g[key],costs[key]=reader(data,t,f'cold/{seed}',1800,144,archive.get(key))
    for name,t in codes.items():read(name,d,t)
    g['source']=list(map(list,BASE))
    g['random']=product(Random(seed).choice(a['finalists']),table,d[0][1][0]) if a['finalists'] else g['source']
    g['library'],costs['library']=library(d)
    g['merge'],costs['merge']=merge(dict(graph=BASE,labels=list(range(4))),d,seed)
    read('freeze',d[:12],table)
    read('repeat',d[:12]+d[8:12],table)
    offers=live(first,ask,table,seed,'cut')
    extras={'blocked':offers.pop('data')[8:],
            'blind':[(tuple(x),ask(x)) for x in coverage()]}
    for name,z in extras.items():read(name,first+z,table)
    costs['blocked_buyer']=offers['bill']
    before=digest(g)
    d=d+[(w,ask(w)) for w in words(f'later/{seed}',16,12)]
    assert before==digest(g)
    late={}
    for name,t in dict(active=table,raw=RAW,prior=p,scratch=simple(d)).items():
        late[name+'32'],costs[name+'32']=reader(d,t,f'cold/{seed}',1800,144)
    return dict(kind=k,seed=seed,data=d,alternatives=extras,blocked=offers,
                archive=archive,agent=a,tokens=tokens,edge=edge,graphs=g,codes=codes,bill=costs,
                programs={str(n):deploy(g['live'],d[:n]) for n in (16,32)},late=late)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    t,u,header=prep(h)
    with (root/f'trial{h}.jsonl').open('x') as f:
        print(json.dumps(header),file=f,flush=True)
        for j in range(4):
            for k in KINDS:
                start=process_time_ns()
                r=row(h,j,k,t,u)
                r['cpu_ns']=process_time_ns()-start
                print(json.dumps(r,separators=(',',':')),file=f,flush=True)
