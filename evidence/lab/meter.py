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
    """Unify causal histories or allocate new states. Propagate an edge
    through EVERY known occurrence before proposing another connection."""
    seq=sequences(d,table)
    rng=Random(seed)
    todo=[((-1,)*4,)]
    outputs=[]
    attempts=0
    while todo and attempts<limit and len(outputs)<quota:
        links=todo.pop()
        attempts+=1
        obs=[[-1]*4 for _ in links]
        pending=Counter()
        failed=False
        for w in seq:
            s=0
            for a,y in w:
                if obs[s][a] not in (-1,y):
                    failed=True
                    break
                obs[s][a]=y
                if links[s][a]<0:
                    pending[s,a]+=1
                    break
                s=links[s][a]
            if failed:break
        if failed:
            bill['reject']+=1
            continue
        if not pending:
            outputs.append((links,tuple(tuple(row) for row in obs)))
            continue
        i,a=max(pending,key=lambda k:(pending[k],rng.random()))
        options=list(range(len(links)))
        rng.shuffle(options)
        options.sort(key=lambda j:-(2*(i==j)+sum(r[a]==j for r in links)))
        if len(links)<max_nodes:options.append(len(links))
        for j in reversed(options):
            row=links[i]
            next_links=links[:i]+(row[:a]+(j,)+row[a+1:],)+links[i+1:]
            if j==len(links):next_links+=((-1,)*4,)
            todo.append(next_links)
    bill.update(nodes=attempts,frontier=len(todo),models=len(outputs))
    return outputs

def finish(links,obs,rng=None):
    rows=[]
    for i,(q,r) in enumerate(zip(links,obs)):
        row=[]
        for a,(j,y) in enumerate(zip(q,r)):
            if j<0:j=i if rng is None else rng.randrange(len(links))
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

def reader(d,table,key,limit=200,quota=16):
    start=process_time_ns()
    bill=Counter()
    q=propose(d,table,key,bill,limit,quota)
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
    g=product(q[0],table,d[0][1][0]) if q else [list(row) for row in BASE]
    bill.update(cpu_ns=process_time_ns()-start)
    return dict(data=d,events=events,graph=g,finalists=q,bill=dict(bill))
