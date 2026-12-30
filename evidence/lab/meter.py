"""Learn how observed changes can be shared across histories.
Input: action words and observations only. All graph construction is symbolic.
"""
from collections import Counter
from itertools import permutations
from random import Random
from time import process_time_ns
from .stream_synth import choose
from .run import digest
from .stream_verify import _fit

ORD=tuple(range(4))
RAW=(ORD,)*4
SUB=tuple(tuple((y-x)%4 for y in ORD) for x in ORD)
ID=tuple(tuple(x for _ in ORD) for x in ORD)
BASE=tuple(tuple(ORD) for _ in ORD)
PERMS=tuple(permutations(ORD))

def align(tasks):
    # Positive pairs match on the last two keys within the same device.
    # Learn reversible row assignments, without target graphs or event labels.
    counts=Counter()
    for d in tasks:
        contexts={}
        for w,y in d:
            for j in range(1,len(w)):
                k=tuple(w[j-1:j+1])
                contexts.setdefault(k,Counter())[y[j],y[j+1]]+=1
        for c in contexts.values():
            for (i,j),v in c.items():
                for (k,l),u in c.items():
                    if i<k:counts[i,j,k,l]+=v*u
    # Optimize exactly over 24^3 encoders modulo renaming emitted symbols.
    import numpy as np
    perms=np.array(PERMS)
    score=np.zeros((1,24,24,24),dtype=np.int64)
    for (i,j,k,l),n in counts.items():
        a,b=[1]*4,[1]*4
        a[i]=b[k]=24
        score+=n*(perms[:,j].reshape(a)[:1]==perms[:,l].reshape(b)[:1])
    vals=score.reshape(-1)
    ii=int(vals.argmax())
    table=(ORD,PERMS[ii//576],PERMS[(ii//24)%24],PERMS[ii%24])
    assert sum(n for (i,j,k,l),n in counts.items() if table[i][j]==table[k][l])==int(vals[ii])
    return table,dict(optimum=int(vals[ii]),ties=int(sum(vals==vals[ii])),pairs=sum(counts.values()))

def sequences(d,table):
    return [tuple((a,table[x][y]) for a,x,y in zip(w,ys,ys[1:])) for w,ys in d]

def build(d,table,seed,bill,limit=200,quota=16,max_nodes=8):
    # Attach each prefix to its observed outgoing effects. Identifications
    # imply further identifications whenever outgoing edges are already bound.
    paths=[{}]
    for seq in sequences(d,table):
        s=0
        for a,y in seq:
            if a not in paths[s]:
                paths[s][a]=(len(paths),y)
                paths.append({})
            s,result=paths[s][a]
            if result!=y:raise ValueError('contradictory observations')
    rng=Random(seed)
    outputs=[]
    tries=0
    assigned=[[-1]*4]
    def add(links,obs,pending,stack):
        while stack:
            s,node=stack.pop()
            for a,(q,y) in paths[node].items():
                if obs[s][a] not in (-1,y):return False
                obs[s][a]=y
                t=links[s][a]
                if t<0:
                    if paths[q]:pending[s,a]=pending.get((s,a),())+(q,)
                else:stack.append((t,q))
        return True
    def search(links,obs,pending,n):
        nonlocal tries
        if tries>=limit or len(outputs)>=quota:return
        tries+=1
        if not pending:
            outputs.append((tuple(map(tuple,links)),tuple(map(tuple,obs))))
            return
        choice=None
        for (s,a),waiting in pending.items():
            required={}
            for w in waiting:
                for b,(_,y) in paths[w].items():
                    if required.setdefault(b,y)!=y:
                        bill['reject']+=1
                        return
            opts=[j for j,u in enumerate(obs) if all(u[b] in (-1,y) for b,y in required.items())]
            if len(links)<n:opts.append(len(links))
            if not opts:
                bill['reject']+=1
                return
            priority=(len(opts),-len(required),-len(waiting),rng.random())
            if choice is None or priority<choice[0]:choice=priority,s,a,opts,required
        _,s,a,opts,need=choice
        def order(j):
            if j==len(links):return (1,0,0)
            return (0,-sum(obs[j][b]==y for b,y in need.items()),rng.random())
        for j in sorted(opts,key=order):
            if tries>=limit or len(outputs)>=quota:break
            q=pending.copy()
            w=q.pop((s,a))
            g=[r[:] for r in links]
            y=[r[:] for r in obs]
            g[s][a]=j
            if j==len(g):
                g.append([-1]*4)
                y.append([-1]*4)
            if add(g,y,q,[(j,m) for m in w]):search(g,y,q,n)
            else:bill['reject']+=1
    obs=[[-1]*4]
    todo={}
    if not add(assigned,obs,todo,[(0,0)]):raise ValueError('bad trie')
    for n in range(1,max_nodes+1):
        search(assigned,obs,todo,n)
        if len(outputs)>=min(quota,4) or tries>=limit:break
    outputs=list(dict.fromkeys(outputs))
    bill.update(nodes=tries,exhausted=int(tries==limit),models=len(outputs))
    return outputs

def finish(links,obs,rng=None):
    rows=[]
    for i,(q,r) in enumerate(zip(links,obs)):
        row=[]
        for a,(j,y) in enumerate(zip(q,r)):
            if j<0:
                dest=[s[a] for s in links if s[a]>=0]
                j=(Counter(dest).most_common(1)[0][0] if dest else i) if rng is None else rng.randrange(len(links))
            if y<0:
                seen=[v[a] for v in obs if v[a]>=0]
                y=(Counter(seen).most_common(1)[0][0] if seen else 0) if rng is None else rng.randrange(4)
            row.append((j,y))
        rows.append(tuple(row))
    return tuple(rows)

def price(m):
    return (len(m),sum(4-max(Counter(row[a] for row in m).values()) for a in ORD),
            sum(j!=i for i,row in enumerate(m) for j,y in row),m)

def propose(d,table,key,bill,limit=200,quota=16):
    rng=Random(key)
    z=build(d,table,key,bill,limit,quota)
    candidates=set()
    for q,v in z:
        candidates.add(finish(q,v))
        if any(-1 in r for r in q):candidates.add(finish(q,v,rng))
    return sorted(candidates,key=price)

def product(m,table,first,with_labels=False):
    # Compile both the discovered mode and the changing visible address.
    states=[(0,first)]
    ids={states[0]:0}
    g=[]
    for node,x in states:
        row=[]
        for j,y in m[node]:
            new=(j,table[x].index(y))
            if new not in ids:
                ids[new]=len(states)
                states.append(new)
            row.append(ids[new])
        g.append(row)
    return (g,[x for node,x in states]) if with_labels else g

def predict(g,w):
    state=0
    a,l=g
    y=[l[state]]
    for u in w:
        state=a[state][u]
        y.append(l[state])
    return tuple(y)

def reader(d,table,key,limit=200,quota=16,archive=None):
    start=process_time_ns()
    bill=Counter()
    q=propose(d,table,key,bill,limit,quota)
    if archive is not None:archive.extend(q[:16])
    g=product(q[0],table,d[0][1][0]) if q else [list(row) for row in BASE]
    bill.update(cpu_ns=process_time_ns()-start)
    return g,dict(bill)

def live(first,reply,table,seed,control='active'):
    start=process_time_ns()
    d=list(first)
    events=[]
    bank=[]
    bill=Counter()
    for j in range(8):
        key='meter/%d/%d'%(seed,j)
        new=propose(d,table,key,bill)
        pool=sorted(set(bank+new),key=price)[:16]
        def fit(m):
            return product(m,table,d[0][1][0],True)
        models=[fit(m) for m in pool]
        rng=Random(key)
        words=[tuple(rng.choices(ORD,k=10)) for _ in range(32)]
        pred=[[predict(m,w) for m in models] for w in words]
        def split(v):
            return 1-sum(n*n for n in Counter(v).values())/len(v)**2 if v else 0.
        x=[[1.,split(p),sum(map(split,zip(*p)))/10,0.,0.] for p in pred]
        i,e=choose([.01,1.,.5,0.,0.],words,pred,x,'cut' if control=='cut' else 'live')
        w=words[i]
        e.update(word=w,prior=digest(d),models=pool)
        stamp=digest(e)
        y=reply(w)
        assert stamp==digest(e)
        bank=[m for m,v in zip(pool,pred[i]) if v==tuple(y)]
        events.append(dict(before=e,stamp=stamp,survived=len(bank)))
        d.append((w,y))
        bill.update(forecasts=len(models)*len(words))
    q=sorted(set(bank+propose(d,table,f'meter/{seed}/8',bill)),key=price)
    if archive is not None:archive.extend(q[:16])
    g=product(q[0],table,d[0][1][0]) if q else [list(row) for row in BASE]
    bill.update(cpu_ns=process_time_ns()-start)
    return dict(data=d,events=events,graph=g,finalists=q,bill=dict(bill))

def choose_code(d,prior):
    # Compression of effects conditional on the last one and two controls.
    # Paired conflict rate. Every candidate is a reversible transformation.
    def risk(table):
        bins={}
        for w in sequences(d,table):
            for j,(a,e) in enumerate(w):
                for n in (1,2):
                    if j>=n-1:
                        k=tuple(x for x,y in w[j+1-n:j+1])
                        bins.setdefault(k,Counter())[e]+=1
        return sum(sum(z.values())**2-sum(x*x for x in z.values()) for z in bins.values())
    return min((RAW,prior),key=risk)

def cycle(order):
    f=[order.index(i) for i in ORD]
    return tuple(tuple((f[j]-f[i])%4 for j in ORD) for i in ORD)

def simple(d):
    # Cheap competing hypothesis: changes follow a four-cycle, with its
    # ordering fitted to this problem only. Include absolute values.
    options=[RAW]+[cycle((0,)+p) for p in permutations((1,2,3))]
    def risk(tab):
        cols=[Counter() for _ in ORD]
        for w in sequences(d,tab):
            for a,e in w:cols[a][e]+=1
        return sum(sum(c.values())-max(c.values(),default=0) for c in cols)
    return min(options,key=risk)

def library(d):
    # All 4^4 one-state programs under each cycle and direct emission.
    # Vectorized predictions use only training observations. Refit each
    # reachable state by the same majority rule as the live deployment.
    import numpy as np
    from itertools import product as cartesian
    start=process_time_ns()
    tables=[RAW]+[cycle((0,)+p) for p in permutations((1,2,3))]
    g=np.array([[[t[x].index(v) for v in z] for x in ORD]
                for t in tables for z in cartesian(ORD,repeat=4)],dtype=np.int32)
    N=len(g)
    votes=np.zeros((N,4,4),dtype=np.int32)
    idx=np.arange(N)
    for w,y in d:
        state=np.full(N,y[0],dtype=np.int32)
        votes[idx,state,y[0]]+=1
        for a,b in zip(w,y[1:],strict=True):
            state=g[idx,state,a]
            votes[idx,state,b]+=1
    hits=votes.max(2).sum(1)
    j=int(hits.argmax())
    q=[d[0][1][0]]
    out=[]
    for i in q:
        row=[]
        for s in g[j,i].tolist():
            if s not in q:q.append(s)
            row.append(q.index(s))
        out.append(row)
    return out,dict(candidates=N,ties=int(sum(hits==hits[j])),hits=int(hits[j]),cpu_ns=process_time_ns()-start)
