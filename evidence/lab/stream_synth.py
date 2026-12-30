"""Infer reusable states parameterized by a calling state, from I/O alone.

A partial program assigns destinations to (instruction, command). A fresh
instruction may be invoked with different callers. Slots may be bound to
another instruction, an ordinary state, or the caller. Learn the number of
instructions, the bindings, and which callers share them. When a transition is
unsupported, keep alternative executable completions for later experiments.
"""
from collections import Counter,deque
from random import Random
from .agent import port
from .policy import STOP,investigate
from .run import digest

FREE,RETURN=-2,-1
BLANK=(FREE,)*4
CAP=5

def walk(g,w):
    s=0
    yield s
    for a in w:
        s=g[s][a]
        yield s

def fit(g,rows):
    counts=[[0]*4 for _ in g]
    for w,y in rows:
        for s,l in zip(walk(g,w),y,strict=True):
            counts[s][l]+=1
    return [c.index(max(c)) for c in counts]

def initial(base,prefix):
    # Source coordinates are hints only during the common initial sample.
    b=tuple(map(tuple,base['graph']))
    keys={}
    seen=set()
    for word,y in prefix:
        for j,s in enumerate(walk(b,word)):
            if keys.setdefault(s,y[j])!=y[j]:
                raise ValueError('inconsistent source during commissioning')
            if j<len(word):
                seen.add((s,word[j]))
    t=tuple(tuple(v if (i,j) in seen else FREE for j,v in enumerate(row)) for i,row in enumerate(b))
    l=tuple(keys.get(i,v) for i,v in enumerate(base['labels']))
    return b,(t,l)


def price(b,h):
    t,y=h
    n=len(b)
    # Reuse a previous abstract binding at another call site. Keep absolute
    # and caller-relative targets distinct even when only one caller is known.
    active=set()
    z=0
    for i,row in enumerate(t):
        if i<n:
            for a,u in enumerate(row):
                if u!=FREE and u!=b[i][a]:
                    z+=1 if (a,u) in active else 5
                    active.add((a,u))
        else:
            # A compact description pays for the first mention of each
            # distinct target and for every exception to a modal binding.
            bound=[u for u in row if u!=FREE]
            z+=9+2*len(set(bound))+(len(bound)-max((bound.count(v) for v in bound),default=0))
    return z

def step(n,h,s,p,a):
    t,y=h
    ref=t[s][a]
    p=s if s<n else p
    if ref==RETURN:
        ref=p
    return ref,p

def light(y,s,p):
    return y[p] if y[s]==RETURN else y[s]

def branch(n,h,s,p,a,v,cost,bind=True):
    # A failed execution can invalidate the last instruction OR an older
    # identification of states. All still viable bindings advance in parallel.
    t,y=h
    p=s if s<n else p
    u=t[s][a]
    if u!=FREE:
        dest=p if u==RETURN else u
        cost['checked']+=1
        if light(y,dest,p)==v:
            yield h,dest,p
        else:
            cost['contradictions']+=1
        return
    def replace(d):
        row=t[s][:a]+(d,)+t[s][a+1:]
        return t[:s]+(row,)+t[s+1:]
    for d in range(-int(bind and s>=n),len(t)):
        dest=p if d==RETURN else d
        cost['checked']+=1
        if light(y,dest,p)==v:
            cost['bound']+=1
            yield (replace(d),y),dest,p
        else:
            cost['contradictions']+=1
    if len(t)<n+(CAP if bind else n*CAP):
        i=len(t)
        for tag in ([v,RETURN] if bind and y[p]==v else [v]):
            cost['bound']+=1
            cost['allocated']+=1
            yield (replace(i)+(BLANK,),y+(tag,)),i,p

def order(rows,mode,seed):
    if mode=='stream':
        return rows
    if mode=='shuffle':
        z=list(rows)
        Random(seed).shuffle(z)
        return z
    # Shortest first, or start with the most diverse observed continuation.
    if mode=='diverse':
        return sorted(rows,key=lambda w:-len(set(zip(w[1],w[0],w[1][1:]))))
    raise ValueError(mode)

def consistent(n,entry,word,obs,cost):
    # Never prune a viable explanation in favor of one already refuted
    # by a known suffix. Stop at the first open instruction.
    h,s,p=entry
    for a,v in zip(word,obs):
        s,p=step(n,h,s,p,a)
        cost['lookahead']+=1
        if s==FREE:
            break
        if light(h[1],s,p)!=v:
            cost['disproved']+=1
            return False
    return True

def update(b,pool,rows,limit,cost,bind=True):
    for word,y in rows:
        current=[(h,0,0) for h in pool]
        for j,(a,v) in enumerate(zip(word,y[1:],strict=True)):
            nxt=[r for h,s,p in current for r in branch(len(b),h,s,p,a,v,cost,bind)]
            cost['propagated']+=len(current)
            if len(nxt)>limit and j+1<len(word):
                nxt=[e for e in nxt if consistent(len(b),e,word[j+1:],y[j+2:],cost)]
            if len(nxt)>limit:
                cost['pruned']+=len(nxt)-limit
                nxt.sort(key=lambda r:price(b,r[0]))
                del nxt[limit:]
            current=nxt
            if not current:
                cost['extinct']+=1
                return []
        pool=[h for h,s,p in current]
    return sorted(pool,key=lambda h:price(b,h))

def complete(b,h,alt=None):
    t,y=h
    g=[]
    for i,row in enumerate(t):
        known=[z for z in row if z!=FREE]
        mode=max(known,key=known.count) if known else i
        g.append(tuple((b[i][a] if i<len(b) else mode) if d==FREE else d for a,d in enumerate(row)))
    if alt is not None:
        i,a,d=alt
        g[i]=g[i][:a]+(d,)+g[i][a+1:]
    return tuple(g),y

def compile_roles(n,h,bind=True):
    t,y=h
    # Reducing to reachable call frames yields a D01-compatible transition program.
    states=[(s,s) for s in range(n)]
    ids={k:i for i,k in enumerate(states)}
    labels=[]
    g=[]
    for s,p in states:
        labels.append(light(y,s,p))
        row=[]
        for a in range(4):
            u,q=step(n,h,s,p,a)
            if u==FREE:
                raise ValueError('unbound')
            key=(u,u if u<n else q)
            if key not in ids:
                ids[key]=len(states)
                states.append(key)
            row.append(ids[key])
        g.append(row)
    return g,labels

def panel(b,pool,count,cost):
    # Collapse duplicates, then challenge even unanimous predictions by
    # filling unvisited edges with alternative destinations.
    n=len(b)
    models=[]
    seen=set()
    def add(f):
        g,y=compile_roles(n,f)
        sig=tuple(map(tuple,g)),tuple(y)
        cost['compiled']+=1
        if sig not in seen:
            seen.add(sig)
            models.append((g,y))
    for h in pool[:count]:
        add(complete(b,h))
        if len(models)>=count//2:
            break
    for h in pool[:3]:
        for a in range(4):
            for i,row in enumerate(h[0]):
                if row[a]==FREE:
                    for d in range(-int(i>=n),len(h[0])):
                        add(complete(b,h,(i,a,d)))
                        if len(models)>=count:
                            return models
    return models

def distinguish(x,y,cost):
    # Search product states for an observable distinguishing continuation.
    todo=deque([(0,0,())])
    done={(0,0)}
    while todo:
        s,t,w=todo.popleft()
        if len(w)>=10:
            continue
        for a,(i,j) in enumerate(zip(x[0][s],y[0][t])):
            cost['suffix_edges']+=1
            if x[1][i]!=y[1][j]:
                return w+(a,)
            if (i,j) not in done:
                done.add((i,j))
                todo.append((i,j,w+(a,)))
    return ()

def dissent(b,pool,records,cost,rng):
    # A membership query on one rival graph. Generate untested connections
    # on concrete call frames, keep only those that survive all past traces.
    t,y=compile_roles(len(b),complete(b,pool[0]))
    counts=Counter()
    for word,_ in records:
        s=0
        for a in word:
            counts[s,a]+=1
            s=t[s][a]
    def survives(g,l):
        for w,target in records:
            s=0
            for a,z in zip(w,target[1:]):
                s=g[s][a]
                cost['counter_steps']+=1
                if l[s]!=z:
                    cost['refuted']+=1
                    return False
        return True
    # Split a transition. If it has been exercised before, only its
    # untested continuations can differ from the original.
    locations=[(s,a) for s,row in enumerate(t) for a in range(4)]
    rng.shuffle(locations)
    locations.sort(key=lambda z:counts[z])
    selected=[]
    # Reuse a latent instruction under a different incoming edge. A previously
    # legal alternative must survive all observations in the new context.
    h=pool[0]
    for a in range(4):
        used={r[a] for r in h[0][:len(b)] if r[a]>=len(b)}
        for u in sorted(used):
            for i,row in enumerate(h[0][:len(b)]):
                if row[a]==u:
                    continue
                f=complete(b,h,(i,a,u))
                g2,y2=compile_roles(len(b),f)
                cost['transplants']+=1
                if survives(g2,y2):
                    selected.append((g2,y2))
    for s,a in locations:
        u=t[s][a]
        suffixes=list(range(4))
        rng.shuffle(suffixes)
        for j in suffixes:
            q=t[u][j]
            alternatives=[i for i,v in enumerate(y) if v!=y[q]]
            if not alternatives:
                continue
            v=rng.choice(alternatives)
            varied=t+[t[u][:]]
            varied[s]=t[s][:]
            varied[s][a]=len(t)
            varied[-1][j]=v
            l=y+[y[u]]
            cost['challengers']+=1
            if survives(varied,l):
                selected.append((varied,l))
                break
        if len(selected)>=8:
            break
    return selected

def offers(b,pool,previous,rng,cost,records=None):
    models=panel(b,pool,18,cost)
    if records is not None:
        models.extend(dissent(b,pool,records,cost,rng))
    g,l=models[0]
    visits=Counter((i,a) for w in previous for i,a in zip(walk(g,w),w))
    candidates={}
    for other in models[1:]:
        w=distinguish(models[0],other,cost)
        if w:
            candidates[w+tuple(rng.choices(range(4),k=10-len(w)))]=1
    while len(candidates)<32:
        candidates[tuple(rng.choices(range(4),k=10))]=0
    forecasts=[]
    xs=[]
    for w in candidates:
        pred=[tuple(z[i] for i in walk(t,w)) for t,z in models]
        forecasts.append(pred)
        cost['forecast_steps']+=len(models)*len(w)
        used=set(zip(walk(g,w),w))
        novelty=sum(visits[x]==0 for x in used)
        counts=Counter(pred)
        risk=1-sum((c/len(pred))**2 for c in counts.values())
        split=sum(len(set(z))>1 for z in zip(*pred))/10
        xs.append([1.,risk,split,novelty/4,sum(1/(1+visits[x]) for x in used)/10])
    return list(candidates),forecasts,xs

class Utility:
    def __init__(self,w):
        self.w=w
    def value(self,x):
        return sum(a*b for a,b in zip(self.w,x))

def choose(w,options,pred,x,mode):
    if mode=='cut':
        x=[[a,0.,0.,d,e] for a,b,c,d,e in x]
    if mode=='fixed':
        w=[0.,1.,1.,.45,.15]
    v=port(options,1)
    logits=investigate(Utility(w),x,v,lambda first,view,action:first[action[1][0]])
    act=max(logits,key=lambda a:(logits[a],a==STOP))
    j=None if act==STOP else act[1][0]
    return j,dict(index=j,alternatives=digest([options,pred]),scores=list(logits.values()),
                 predictions=pred[j] if j is not None else [],features=x[j] if j is not None else [])
