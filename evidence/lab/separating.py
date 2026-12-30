"""Form executable rivals from partial hypotheses. No host or scorer imports."""
from collections import Counter,deque
from random import Random
from time import process_time_ns
from .workflow import (compile_machine,finish,put,view,encode,calibrate,
                       extend,recover,consistent_source,constrained,export,challenge)
from .stream_synth import choose
from .run import digest

def separation(m,v):
    # Both predict effects in a common observable coordinate. A different
    # effect is visible on the first command on which they differ.
    todo=deque([(0,0,())])
    seen=set()
    while todo:
        i,j,w=todo.popleft()
        if (i,j) in seen or len(w)==10:continue
        seen.add((i,j))
        for a in range(4):
            z=w+(a,)
            if m[i][1][a]!=v[j][1][a]:return z
            todo.append((m[i][0][a],v[j][0][a],z))
    return None

def candidates(m,pool,prior):
    for v,c in pool[1:16]:
        yield finish(v,prior)
    for i,(links,role) in enumerate(m):
        for a in range(4):
            for t in range(len(m)):
                if t!=links[a]:yield put(m,i,(put(links,a,t),role))
            for x in range(3):
                if x!=role[a]:yield put(m,i,(links,put(role,a,x)))
            # Insert a state indistinguishable on all but one continuation.
            if len(m)>=6:continue
            q,r=m[links[a]]
            for b in range(4):
                for x in range(3):
                    if x!=r[b]:
                        yield put(m,i,(put(links,a,len(m)),role))+((q,put(r,b,x)),)

def agrees(v,seq,bill):
    for word in seq:
        s=0
        for a,x in word:
            bill['validated']+=1
            if v[s][1][a]!=x:return False
            s=v[s][0][a]
    return True

def paths(g):
    todo=[0]
    words={0:()}
    for s in todo:
        for a,t in enumerate(g[s]):
            if t not in words:
                words[t]=words[s]+(a,)
                todo.append(t)
    return words

def visits(g,w):
    i=0
    z={0}
    for a in w:
        i=g[i][a]
        z.add(i)
    return z

def construct(b,pool,prior,d,rng,mode,bill):
    m=finish(pool[0][0],prior)
    lead=compile_machine(b,m)
    g=lead[0]
    known=set().union(*(visits(g,w) for w,y in d))
    seq=[encode(b,row) for row in d]
    assert agrees(m,seq,bill)
    padding=lambda w:w+tuple(rng.choices(range(4),k=10-len(w)))
    words=[padding(()) for _ in range(32)]
    for s,w in paths(g).items():
        if len(w)<=10 and s not in known:
            words.extend(padding(w) for _ in range(3))
    rivals=[]
    seen=set()
    if mode!='coverage':
        for v in candidates(m,pool,prior):
            bill['attempts']+=1
            if v==m or v in seen:continue
            seen.add(v)
            if not agrees(v,seq,bill):continue
            w=separation(m,v)
            if w is None:continue
            rival=compile_machine(b,v)
            assert view(lead,w)!=view(rival,w)
            rivals.append(rival)
            words.append(padding(w))
    words=list(dict.fromkeys(words))
    pred=[[view(z,w) for z in [lead]+rivals] for w in words]
    features=[]
    for w,p in zip(words,pred):
        separate=sum(v!=p[0] for v in p[1:])/max(1,len(rivals))
        fresh=len(visits(g,w)-known)
        features.append([.01,separate,0.,float(fresh),0.])
    j,e=choose([1.,1.,0.,.25,0.],words,pred,features,'cut' if mode=='cut' else 'live')
    bill.update(offers=len(words),rivals=len(rivals),forecasts=len(pred)*(1+len(rivals)))
    assert j is not None
    return words[j],e

def buy(b,d,pool,p,key,mode):
    """Generator pauses before any paid reply. Resume with observations only."""
    bill=Counter()
    d=list(d)
    start=process_time_ns()
    for i in (6,7):
        rng=Random(f'wf/{key}/{i}')
        w=tuple(rng.choices(range(4),k=10))
        ev=dict(index=None,predictions=[])
        if pool:
            if mode=='original':
                options,preds,x=challenge(b,pool,p,rng,bill)
                j,ev=choose([.01,.5,1.,0.,0.],options,preds,x,'live')
                if j is not None:w=options[j]
            else:
                w,ev=construct(b,pool,p,d,rng,mode,bill)
        ev.update(before=digest(pool),prior=digest(d),word=w)
        bill['cpu_ns']+=process_time_ns()-start
        y=yield ev
        start=process_time_ns()
        d.append((w,y))
        pool=extend(pool,[encode(b,d[-1])],p,bill) if pool else []
        if not pool:
            bill['reopen']+=1
            pool=recover(b,d,p,bill,384,'diverse')
        ev.update(after=digest(pool),size=len(pool))
    g=b['graph'] if consistent_source(b,d) else export(b,pool,p)
    if not pool and not consistent_source(b,d):
        bill['rescue']+=1
        g=constrained(b,d,p,bill) or g
    bill['cpu_ns']+=process_time_ns()-start
    return g,d,dict(bill)
