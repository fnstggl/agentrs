"""Synthesize delayed data flow by following observed outputs backwards.

The language has only reset constants, assignments and simultaneous copies.
Unknown sources are introduced on demand. No buffer methods or host access.
"""
from collections import Counter
from random import Random
from math import log
from time import process_time_ns
from .graph import Program
from .stream_synth import choose
from .run import digest

# Negative sources are the three constants -1,-2,-3. None is unbound.
FREE=(None,)*4

def start(data):
    labels=[]
    for w,y in data[:8]:
        for x in y:
            if x not in labels:labels.append(x)
    assert len(labels)==3
    row=[None]*4
    for w,y in data[:8]:
        for a,v in zip(w,y[1:],strict=True):
            s=-1-labels.index(v)
            assert row[a] in (None,s)
            row[a]=s
    return tuple(labels),(tuple(row),)

def flatten(m):
    init=(0,)*len(m)
    states=[init]
    ids={init:0}
    graph=[]
    for s in states:
        row=[]
        for a in range(4):
            t=tuple(s[v] if v>=0 else -1-v for v in (r[a] for r in m))
            if t not in ids:
                ids[t]=len(states)
                states.append(t)
            row.append(ids[t])
        graph.append(row)
    return graph,states

def predict(m,w):
    s=(0,)*len(m)
    y=[0]
    for a in w:
        s=tuple(s[v] if v>=0 else -1-v for v in (r[a] for r in m))
        y.append(s[0])
    return tuple(y)

def compile_graph(m,weights):
    nodes=[]
    def add(*op):
        nodes.append(list(op))
        return len(nodes)-1
    inp=add('input')
    refs={i:add('read',i) for i in range(len(m))}
    for i in range(3):refs[-i-1]=add('constant',i)
    cond=[add('compare',inp,add('constant',j)) for j in range(3)]
    for i,row in enumerate(m):
        v=refs[row[3]]
        for a in range(2,-1,-1):
            if row[a]!=row[3]:v=add('select',cond[a],refs[row[a]],v)
        add('write',i,v)
    out=add('gather',refs[0],list(weights))
    return Program(dict(initial=[0]*len(m),nodes=nodes,out=out)).dump()

def refit(m,d):
    # No character labels or state IDs from inference. Reset and accumulate
    # observations routed to the generated graph's visible output address.
    votes=[[0]*4 for _ in range(3)]
    for w,y in d:
        for i,t in zip(predict(m,w),y,strict=True):votes[i][t]+=1
    return tuple(v.index(max(v)) for v in votes)

def examples(data,labels):
    return [(tuple(w[:j][::-1]),labels.index(y[j])) for w,y in data for j in range(1,len(y))]

def replace(m,i,a,t):
    r=m[i]
    return m[:i]+(r[:a]+(t,)+r[a+1:],)+m[i+1:]+((FREE,) if t==len(m) else ())

def solve(root,seq,bill,seed,cap=160,quota=14,max_size=5):
    """Infer which past reading each wire must reproduce. A pair (slot,
    input history) has at most one value, even at intermediate hidden slots.
    Extend only bindings that can satisfy every implied reading to date.
    """
    rng=Random(seed)
    ids={():0}
    parents=[None]
    demands={}
    for w,y in seq:
        if w not in ids:
            ids[w]=len(ids)
            parents.append((w[0],ids[w[1:]]))
        assert demands.setdefault(ids[w],y)==y
    def close(m,known,stack):
        pending={}
        while stack:
            s,h,y=stack.pop()
            bill['propagated']+=1
            if h==0:
                if y!=0:return None
                continue
            if h in known[s]:
                if known[s][h]!=y:return None
                continue
            known[s][h]=y
            a,k=parents[h]
            t=m[s][a]
            if t is None:pending.setdefault((s,a),{})[k]=y
            elif t<0:
                if -1-t!=y:return None
            else:stack.append((t,k,y))
        return pending
    # Only the unresolved frontier needs to be updated when an edge binds.
    init=[{0:0}]
    q=close(root,init,[(0,h,y) for h,y in demands.items()])
    if q is None:return []
    todo=[(root,init,q)]
    ans=[]
    local=0
    while todo and local<cap and len(ans)<quota:
        m,known,pending=todo.pop()
        local+=1
        if not pending:
            ans.append(m)
            continue
        choice=None
        for edge,req in pending.items():
            values=set(req.values())
            opts=[]
            if len(values)==1:opts.append(-1-next(iter(values)))
            for j,row in enumerate(known):
                if all(row.get(k,y)==y for k,y in req.items()):opts.append(j)
            if len(m)<max_size and req.get(0,0)==0:opts.append(len(m))
            if not opts:
                choice=None
                break
            key=(len(opts),-len(values),-len(req),rng.random())
            if choice is None or key<choice[0]:choice=key,edge,opts
        if choice is None:
            bill['conflicts']+=1
            continue
        _,(i,a),opts=choice
        req=pending[i,a]
        # Existing sources explaining many forced values are cheap.
        def order(t):
            if t<0:return -1,0,0
            if t==len(m):return 1,0,0
            return 0,-sum(k in known[t] for k in req),rng.random()
        for t in sorted(opts,key=order,reverse=True):
            child=replace(m,i,a,t)
            ks=[v.copy() for v in known]
            q=pending.copy()
            del q[i,a]
            if t>=0:
                if t==len(m):ks.append({0:0})
                add=close(child,ks,[(t,k,y) for k,y in req.items()])
                if add is None:
                    bill['conflicts']+=1
                    continue
                for key,u in add.items():q[key]=q.get(key,{})|u
            todo.append((child,ks,q))
    bill.update(expanded=local,frontier=len(todo),partial=len(ans))
    return ans

def tag(i,v):
    if v<0:return 'reset' if v==-1 else 'symbol'
    if v==i:return 'self'
    if v<i:return 'older'
    return 'newer'

def prior(samples):
    # Estimate per-position copy frequencies from small previously induced
    # programs. Position classes use neither command identity nor host IDs.
    c=Counter()
    for m in samples:
        for i,r in enumerate(m):
            for a,v in enumerate(r):
                if v is not None:c[i==0,m[0][a] in (-2,-3),tag(i,v)]+=1
    return c

def cost(m,c):
    value=2.*len(m)
    for i,row in enumerate(m):
        for a,v in enumerate(row):
            k=(i==0,m[0][a] in (-2,-3))
            value-=log((c[k+(tag(i,v),)]+1)/(5+sum(c[k+(j,)] for j in ('reset','symbol','self','older','newer'))))
    return value

def complete(m,rng,simple):
    def fill(i):
        return i if simple else rng.randrange(-3,len(m))
    return tuple(tuple(v if v is not None else fill(i) for v in row) for i,row in enumerate(m))

def generate(data,c,key,bill,cap=160,quota=14,method="depth"):
    labels,root=start(data)
    seq=examples(data,labels)
    rng=Random(key)
    if method=="depth":
        # Spend a single expansion budget across all widths. Include one
        # more width for dissent when only a tiny solution set was found.
        parts=[]
        seen=set()
        start_n=bill['expanded']
        for n in range(1,6):
            free=cap-(bill['expanded']-start_n)
            if free<=0 or len(parts)>=quota:break
            for g in solve(root,seq,bill,key,free,quota-len(parts),n):
                if g not in seen:
                    parts.append(g)
                    seen.add(g)
    else:
        from .spool_first import solve as first
        parts=(first if method=="original" else solve)(root,seq,bill,key,cap,quota)
    raw=[]
    for m in parts:
        raw.append(complete(m,rng,True))
        for _ in range(3):
            # Unconstrained sources can point to genuinely new hidden slots.
            x=m
            if len(x)<5 and rng.random()<.65 and any(None in row for row in x):
                l=[(i,a) for i,r in enumerate(x) for a,v in enumerate(r) if v is None]
                i,a=rng.choice(l)
                x=replace(x,i,a,len(x))
            raw.append(complete(x,rng,False))
    bill['raw']+=len(raw)
    return list(dict.fromkeys(raw))

def encode(m,states):
    # Exact behavioral key by canonicalizing the minimal reachable machine.
    g,s=states
    block=[x[0] for x in s]
    while True:
        ids={}
        new=[]
        for i,row in enumerate(g):
            label=(block[i],*(block[t] for t in row))
            new.append(ids.setdefault(label,len(ids)))
        if new==block:break
        block=new
    seen=set()
    signature=[]
    for i,row in enumerate(g):
        if block[i] not in seen:
            seen.add(block[i])
            signature.append((s[i][0],*(block[t] for t in row)))
    return tuple(signature)

def rank(models,c,bill):
    seen=set()
    keep=[]
    for m in sorted(set(models),key=lambda m:(cost(m,c),m)):
        graph=flatten(m)
        bill['states']+=len(graph[0])
        z=encode(m,graph)
        if z not in seen:
            seen.add(z)
            keep.append(m)
    return keep

def forecast(m,w,labels):
    return tuple(labels[v] for v in predict(m,w))

def ask(pool,labels,key,bill):
    rng=Random(key)
    words=[tuple(rng.choices(range(4),k=10)) for _ in range(32)]
    candidates=pool[:16]
    pred=[[forecast(m,w,labels) for m in candidates] for w in words]
    feats=[]
    for p in pred:
        def diversity(x):
            return 1.-sum(v*v for v in Counter(x).values())/len(x)**2 if x else 0.
        feats.append([1.,diversity(p),sum(diversity(q) for q in zip(*p))/10,0.,0.])
    j,ev=choose([.01,1.,.5,0.,0.],words,pred,feats,'live')
    bill['forecasts']+=len(words)*len(candidates)
    return words[j],ev,candidates

def fit_all(m,d,labels):
    return all(forecast(m,w,labels)==tuple(y) for w,y in d)

def incumbent(root):
    return (tuple(0 if v is None else v for v in root[0]),)

def interact(first,reply,c,seed,forced=None,retain=True,buyer=ask):
    data=list(first)
    labels,root=start(first)
    bank=[]
    bill=Counter()
    events=[]
    t0=process_time_ns()
    for i in range(8):
        key=f'{seed}/{i}'
        fresh=generate(data,c,key,bill)
        pool=rank(bank+fresh,c,bill)
        w,ev,candidates=buyer(pool,labels,key,bill)
        if forced is not None:
            w=tuple(forced[i])
            ev['predictions']=[forecast(m,w,labels) for m in candidates]
        ev.update(word=w,candidates=candidates,prior=digest(data),carried=bank)
        # Seal forecasts and wirings before releasing the chosen reply.
        seal=digest(ev)
        y=tuple(reply(w))
        assert seal==digest(ev)
        bank=[m for m,p in zip(candidates,ev['predictions'],strict=True) if tuple(p)==y]
        events.append(dict(before=ev,seal=seal,survivors=bank))
        if not retain:bank=[]
        data.append((w,y))
    fresh=generate(data,c,f'{seed}/8',bill)
    pool=rank(bank+fresh,c,bill)
    winner=pool[0] if pool else incumbent(root)
    bill.update(cpu_ns=process_time_ns()-t0)
    return dict(data=data,events=events,winner=winner,bill=dict(bill),
                finalists=pool,retained=winner in bank)

def batch(d,c,key,cap=1440,quota=126,method="depth"):
    t=process_time_ns()
    bill=Counter()
    # rank() removes aliases after sorting, so the first item is unchanged.
    pool=generate(d,c,key,bill,cap,quota,method)
    pool=sorted(pool,key=lambda m:(cost(m,c),m))[:1]
    bill['cpu_ns']=process_time_ns()-t
    return (pool[0] if pool else incumbent(start(d)[1])),dict(bill)
