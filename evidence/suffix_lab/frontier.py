"""Diagnostic repair. Retain delayed ambiguities and ask a separating question."""
from itertools import product
from collections import Counter
from .mixed import catalog,undo,single,wrap,closure,consistent,observed,L,KEYS
from .algebra import shortest
from lab.merge_transducer import predict

def layer(op,rows,t,taps,first,bill):
    # At t, the only new tap for a is t - first[a]. It occurs once
    # in a word iff a is present there at its global minimum offset.
    active=[a for a in KEYS if first[a]<=t]
    constraints=[]
    for w,y in rows:
        mask=sum(1<<a for a in active if w[first[a]]==a)
        rhs=y[t]^single(w,t,taps,op,bill)
        constraints.append((mask,rhs))
    # Four inputs. Enumerate the entire layer including null directions.
    for v in product((0,1),repeat=len(active)):
        bitset=sum(b<<a for a,b in zip(active,v))
        bill['assignments']+=1
        if all((mask&bitset).bit_count()%2==rhs for mask,rhs in constraints):
            out=[list(k) for k in taps]
            for a,b in zip(active,v):out[a].append(b)
            yield out

def invert(op,rows,bill,limit):
    first=[min((i for w,_ in rows for i,x in enumerate(w) if x==a),default=L) for a in KEYS]
    pool=[[[] for _ in KEYS]]
    for t in range(L):
        nextpool=[]
        for K in pool:
            for h in layer(op,rows,t,K,first,bill):
                nextpool.append(h)
                if len(nextpool)>limit:return None,('censored',t)
        if not nextpool:return [],('conflict',t)
        pool=nextpool
    hidden=[(a,i) for a in KEYS for i in range(L-first[a],L)]
    if len(pool)*(1<<len(hidden))>limit:return None,('censored',L)
    complete=[]
    for K in pool:
        for bits in product((0,1),repeat=len(hidden)):
            taps=[list(v) for v in K]
            for (a,i),b in zip(hidden,bits):
                assert i==len(taps[a])
                taps[a].append(b)
            complete.append(taps)
    return complete,('hidden',hidden)

def simulate(op,rule,K,w):
    # This evaluator does not require the whole graph to fit in the VM.
    y=[]
    mem=0
    bill=Counter()
    for t in range(len(w)):
        z=single(w,t,K,op,bill)
        y.append(z^((rule>>mem)&1))
        mem=(2*mem+z)%4
    return y

def seek(rows,limit=64):
    observed(rows)
    bill=Counter()
    ops=catalog(bill)
    live=[]
    lost=[]
    clipped=[]
    for r in range(16):
        data=[(w,undo(y,r)) for w,y in rows]
        for j,op in enumerate(ops):
            solutions,status=invert(op,data,bill,limit)
            if solutions is None:
                clipped.append((r,j,status));continue
            if not solutions:
                lost.append((r,j,status));continue
            for K in solutions:
                # A state cap limits deployment. It is not a contradiction.
                G=closure(op,K,bill)
                if G is not None:
                    G=wrap(G,r)
                    if not consistent(G,rows,bill):raise ValueError('inversion mismatch')
                live.append(dict(rule=r,op=op,taps=K,graph=G,hidden=status[1]))
    return dict(live=live,lost=lost,censored=clipped,bill=bill)

def query(search,seen):
    candidates=search['live']
    if search['censored']:return dict(status='incomplete')
    if not candidates:return dict(status='misspecified')
    if len(candidates)==1:
        return dict(status='single' if candidates[0]['graph'] else 'unexportable')
    def forecast(c,w):
        return simulate(c['op'],c['rule'],c['taps'],w)
    probes={(a,)*L for a in KEYS}
    for c in candidates:
        if c['graph'] is not None and candidates[0]['graph'] is not None:
            w=shortest(candidates[0]['graph'],c['graph'])
            if w:probes.add(w+(0,)*(L-len(w)))
    best=None
    for w in sorted(probes-set(seen)):
        pred=[forecast(c,w) for c in candidates]
        sizes=Counter(tuple(p) for p in pred)
        utility=len(pred)**2-sum(k*k for k in sizes.values())
        if utility and (best is None or best['utility']<utility):
            best=dict(status='query',word=w,forecasts=pred,utility=utility)
    return best or dict(status='unresolved')

def retain(search,offer,word,y):
    if offer['status']!='query' or tuple(offer['word'])!=tuple(word):raise ValueError('wrong question')
    if len(y)!=L or any(i not in (0,1) for i in y):raise ValueError('wrong reply')
    survivors=[]
    for p,c in zip(offer['forecasts'],search['live'],strict=True):
        if list(p)!=simulate(c['op'],c['rule'],c['taps'],word):raise ValueError('stale forecast')
        if list(p)==list(y):survivors.append(c)
    return dict(search,live=survivors,removed=len(search['live'])-len(survivors))
