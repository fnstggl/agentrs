"""Replay fixed public questions. Learn a set of interchangeable effect codes."""
from collections import Counter,defaultdict
from itertools import product as cartesian
import json,sys
from pathlib import Path
from time import process_time_ns
from .meter import ORD,PERMS,BASE,RAW,product,choose_code,propose,price,predict,reader
from .worlds.format_meter import instrument,words
from .stream_session import build,deploy

def ties(tasks):
    # Independently score all row assignments. Count each cross-address
    # observation pair exactly once. First row fixes the naming convention.
    import numpy as np
    codes=np.array([(ORD,*p) for p in cartesian(PERMS,repeat=3)],dtype=np.int16)
    scores=np.zeros(len(codes),dtype=np.int64)
    for d in tasks:
        bins=defaultdict(Counter)
        for word,ys in d:
            for i in range(1,len(word)):
                bins[word[i-1],word[i]][ys[i],ys[i+1]]+=1
        for c in bins.values():
            for (x,y),a in c.items():
                for (u,v),b in c.items():
                    if x<u:scores+=(codes[:,x,y]==codes[:,u,v]).astype(np.int64)*a*b
    return [tuple(map(tuple,m.tolist())) for m in codes[scores==scores.max()]],int(scores.max())

def memory(h):
    practice=[]
    for i in range(12):
        seed=63000000+h*100+i
        ask=instrument(h,seed,'practice')
        practice.append([(w,ask(w)) for w in words(f'past/{seed}',16,12)])
    return ties(practice)

def collisions(d,t):
    bins=defaultdict(Counter)
    for w,y in d:
        for i,a in enumerate(w):
            effect=t[y[i]][y[i+1]]
            bins[a,][effect]+=1
            if i:bins[w[i-1],a][effect]+=1
    return sum(sum(c.values())**2-sum(n*n for n in c.values()) for c in bins.values())

def revision(first,answers,options,seed,delayed=False):
    assert len(first)==8
    d=first[:]
    menu=options if choose_code(first,options[0])!=RAW else [RAW]
    pool=[]
    receipt=[]
    init=first[0][1][0]
    previous=None
    for i,cap in enumerate([100]*8+[1000] if delayed else [200]*9):
        t=min(menu,key=lambda m:collisions(d,m)) if len(menu)>1 else menu[0]
        if previous!=t:pool=[]
        previous=t
        bill=Counter()
        new=propose(d,t,f'meter/{seed}/{i}',bill,limit=cap)
        pool=sorted(set(pool+new),key=price)[:16]
        receipt.append(dict(code=t,bill=dict(bill),cap=cap,candidates=len(pool)))
        if i<8:
            w,y=next(answers)
            pool=[m for m in pool if list(predict(product(m,t,init,True),w))==list(y)]
            d.append((w,y))
    assert next(answers,None) is None
    return (product(pool[0],t,init) if pool else list(map(list,BASE))),receipt

def solve(h,folder):
    head,*rows=map(json.loads,(folder/f'trial{h}.jsonl').read_text().splitlines())
    assert len(rows)==20 and head['history']==h
    start=process_time_ns()
    opts,score=memory(h)
    learned=head['learned']
    assert score==learned['optimum'] and len(opts)==learned['ties']
    assert [list(row) for row in opts[0]]==learned['table']
    yield dict(history=h,options=opts,score=score,cpu_ns=process_time_ns()-start)
    for r in rows:
        d=r['data'][:16]
        result={}
        for name,prior,late in [('original',opts[:1],False),('ties',opts,False),
                                ('delayed',opts[:1],True),('both',opts,True),('cold',opts,None)]:
            start=process_time_ns()
            if late is None:
                t=result['both']['log'][-1]['code']
                g,bill=reader(d,t,f"cold/{r['seed']}",1800,144)
                log=[dict(code=t,bill=bill,cap=1800,candidates=bill['models'])]
            else:
                g,log=revision(d[:8],iter(d[8:]),prior,r['seed'],late)
            elapsed=process_time_ns()-start
            if name=='original':
                assert g==r['graphs']['live']
                assert sum(x['bill']['nodes'] for x in log)==r['bill']['live']['nodes']
            edits,variants,edge=build(dict(graph=[[0]*4],labels=[0]),g,d)
            result[name]=dict(graph=g,log=log,cpu_ns=elapsed,edits=edits,export16=deploy(g,d))
        yield dict(seed=r['seed'],kind=r['kind'],arms=result)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    folder,h=Path(sys.argv[1]),int(sys.argv[2])
    with (folder/f'repair{h}.jsonl').open('x') as f:
        for r in solve(h,folder):
            print(json.dumps(r,separators=(',',':')),file=f,flush=True)
