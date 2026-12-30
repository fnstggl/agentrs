"""Learn the binary stream operation, then compile reachable residual memories."""
from collections import Counter,deque
from itertools import product
from time import process_time_ns
from lab.merge_transducer import learn,predict,compile_table
from lab.graph import Program

L=12
KEYS=range(4)

def operators():
    # A state observes an unordered pair of bits 00, mixed or 11.
    # Neutrality fixes 00 and mixed entries only in the initial state.
    for v in (0,1):
        yield (((0,0),(1,0),(v,0)),)
    for v in (0,1):
        for other in product(tuple(product(range(2),repeat=2)),repeat=3):
            yield (((0,0),(1,0),(v,1)),other)

def associative(op,bill):
    # Check (x*y)*z and x*(y*z) as stream transformers for ALL lengths.
    seen={(0,0,0,0)}
    todo=list(seen)
    while todo:
        i,j,k,l=todo.pop()
        for a,b,c in product(range(2),repeat=3):
            bill['triples']+=1
            t,u=op[i][a+b]
            p,v=op[j][t+c]
            s,w=op[k][b+c]
            q,r=op[l][a+s]
            if p!=q:return False
            h=(u,v,w,r)
            if h not in seen:
                seen.add(h);todo.append(h)
    return True

def combine(op,x,y,bill):
    # Finite-support words only. If quiescence cannot be established,
    # reject the representation even when training would not expose it.
    s=0
    out=[]
    for i in range(max(len(x),len(y))+len(op)):
        bill['steps']+=1
        t,s=op[s][(x[i] if i<len(x) else 0)+(y[i] if i<len(y) else 0)]
        out.append(t)
    if s:return None
    while out and not out[-1]:out.pop()
    return tuple(out)

def closure(op,kernels,bill,cap=96):
    ids={():0}
    queue=deque([()])
    T=[]
    while queue:
        m=queue.popleft()
        row=[]
        for col in kernels:
            z=combine(op,m,col,bill)
            if z is None:return None
            h=z[1:]
            if h not in ids:
                if len(ids)>=cap:return None
                ids[h]=len(ids);queue.append(h)
            row.append((z[0] if z else 0,ids[h]))
        T.append(row)
    return T

def consistent(T,data,bill):
    for w,y in data:
        s=0
        for a,b in zip(w,y,strict=True):
            bill['checks']+=1
            v,s=T[s][a]
            if v!=b:return False
    return True

def observed(data):
    all_={}
    for w,y in data:
        if len(w)!=L or len(y)!=L:raise ValueError('wrong trace length')
        for i in range(1,L+1):
            if all_.setdefault(w[:i],y[:i])!=y[:i]:raise ValueError('non-determinism')
    return all_

def infer(data):
    start=process_time_ns()
    obs=observed(data)
    bill=Counter()
    proposals=[]
    for idle in KEYS:
        if obs.get((idle,)*L)!=(0,)*L:continue
        responses=[obs.get((x,)+(idle,)*(L-1)) for x in KEYS]
        if None in responses:continue
        # Assume unobserved tails have no activity. This is a hypothesis.
        for op in operators():
            bill['proposed']+=1
            if not associative(op,bill):
                bill['nonassociative']+=1;continue
            graph=closure(op,responses,bill)
            if graph is None:
                bill['unclosed']+=1;continue
            if not consistent(graph,data,bill):
                bill['contradicted']+=1;continue
            proposals.append((len(graph),len(op),idle,op,graph))
    bill['consistent']=len(proposals)
    ordinary,cost=learn(data,4)
    if ordinary is None:raise ValueError('merge budget')
    g=ordinary
    info=None
    if proposals:
        n,_,idle,op,g=min(proposals)
        info=dict(neutral=idle,combine=op,states=n)
    return g,dict(operation=info,work=dict(bill),merge=dict(cost),cpu_ns=process_time_ns()-start),ordinary

def shortest(A,B,depth=L):
    q=deque([(0,0,())])
    seen={(0,0)}
    while q:
        a,b,w=q.popleft()
        if len(w)==depth:continue
        for x in KEYS:
            u,i=A[a][x];v,j=B[b][x]
            if u!=v:return w+(x,)
            if (i,j) not in seen:
                seen.add((i,j));q.append((i,j,w+(x,)))
    return None

def cut(g,data):
    count=Counter()
    for w,y in data:
        s=0
        for x in w:
            if g[s][x][1]:count[s,x]+=1
            s=g[s][x][1]
    h=[list(row) for row in g]
    if not count:return h,None
    i,j=max(count,key=count.get)
    h[i][j]=(g[i][j][0],0)
    return h,(i,j)

def sham(g):
    order=[0]+list(range(len(g)-1,0,-1))
    return [[(y,order[j]) for y,j in g[i]] for i in order]

def distinguish(g,data,seen):
    # Find prefixes merged by g, with a known outcome on one side
    # and an untested continuation on the other. The generated rival
    # is the prefix trie with one unseen edge predicting the other bit.
    paths={}
    for w,y in data:
        s=0
        for j,x in enumerate(w):
            if j<9:paths[w[:j]]=s
            s=g[s][x][1]
    for p in sorted(paths,key=lambda v:(len(v),v)):
        for q in sorted(paths,key=lambda v:(len(v),v)):
            if p==q or paths[p]!=paths[q]:continue
            for x in KEYS:
                if p+(x,) in seen and q+(x,) not in seen:
                    def pad(v):
                        return next((v+tail for tail in product(KEYS,repeat=L-len(v)) if v+tail not in seen),None)
                    a,b=pad(p+(x,)),pad(q+(x,))
                    if a and b:return [a,b],(p,q,x)
    return None,None

def challenge(data,word,index):
    # The trie represents every paid history separately. Override one
    # unobserved transition and no recorded output, complete others to root.
    from lab.merge_transducer import prefix
    tree=prefix(data)
    table=[[n.get(x,(0,0)) for x in KEYS] for n in tree]
    j=0
    g=learn(data,4)[0]
    for i,x in enumerate(word):
        if x not in tree[j]:
            table[j][x]=(1-predict(g,word)[i],0)
            break
        j=tree[j][x][1]
    assert all(predict(table,x)==list(y) for x,y in data)
    return table

def request(data,stage,broken):
    seen=observed(data)
    g,meta,_=infer(data)
    idle=next((j for j in KEYS if seen.get((j,)*L)==(0,)*L),None)
    witness=None
    reason='neutral'
    if stage<2:
        asks=[(j,)*L for j in (2*stage,2*stage+1)]
    elif idle is not None and stage in (2,3):
        reason='isolate'
        other=[j for j in KEYS if j!=idle]
        tail=(idle+1)%4 if broken else idle
        asks=[(j,)+(tail,)*(L-1) for j in other[2*(stage-2):2*(stage-1)]]
        if len(asks)==1:asks.append(tuple(other[i%3] for i in range(L)))
    else:
        reason='split'
        asks,witness=distinguish(g,data,seen)
        if not asks:return None,dict(reason='stop',before=meta)
    # Demand fresh words even in the broken intervention.
    for i,q in enumerate(asks):
        if q in seen or q in asks[:i]:
            asks[i]=next(w for w in product(KEYS,repeat=L) if w not in seen and w not in asks)
    rival=challenge(data,asks[-1],-1)
    hypotheses=[g,rival]
    proposals=[[predict(h,w) for w in asks] for h in hypotheses]
    assert proposals[0]!=proposals[1]
    return asks,dict(reason=reason,pair=witness,before=meta,forecasts=proposals)

def investigate(initial,ask,broken=False):
    data=list(initial)
    log=[]
    for i in range(4):
        t=process_time_ns()
        offers,event=request(data,i,broken)
        event['decision_ns']=process_time_ns()-t
        log.append(event)
        if offers is None:break
        replies=[ask(w) for w in offers]
        data.extend(zip(offers,replies))
        event.update(words=offers,answers=replies)
        if event['pair']:
            p,q,x=event['pair']
            event['disproved']=replies[0][len(p)]!=replies[1][len(q)]
    return data,log
