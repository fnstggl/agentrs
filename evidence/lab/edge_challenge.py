"""Falsify a provisional merge by generating an executable local exception."""
from collections import Counter,deque
from random import Random
from time import process_time_ns
from .distinctions import History,propose,build,deploy,digest,predict
from .stream_session import fit

def separate(m,n,limit=10):
    g,y=m
    h,z=n
    todo=deque([(0,0,())])
    seen=set()
    while todo:
        u,v,w=todo.popleft()
        if (u,v) in seen:continue
        seen.add((u,v))
        if y[u]!=z[v]:return w
        if len(w)<limit:
            for a in range(4):todo.append((g[u][a],h[v][a],w+(a,)))

def consistent(model,d):
    g,y=model
    for w,v in d:
        q=0
        for i,a in enumerate(w):
            q=g[q][a]
            if y[q]!=v[i+1]:return False
    return True

def alternatives(m,d,key,bill):
    # Each edit changes an edge or inserts a clone with one exceptional edge.
    # The model must fit the entire prior record without changing its labels.
    g,y=m
    n=len(g)
    edits=[(i,a,b,t) for i in range(n) for a in range(4)
           for b in range(-1,4) for t in range(n)
           if t!=(g[i][a] if b<0 else g[g[i][a]][b])]
    rng=Random(key)
    rng.shuffle(edits)
    by_word={}
    for i,a,b,t in edits[:512]:
        bill['attempts']+=1
        h=[row[:] for row in g]
        z=y[:]
        if b<0:h[i][a]=t
        else:
            h.append(g[g[i][a]][:])
            z.append(y[g[i][a]])
            h[i][a]=n
            h[n][b]=t
        if not consistent((h,z),d):
            bill['contradictions']+=1
            continue
        w=separate(m,(h,z))
        if w is None:
            bill['no_witness']+=1
            continue
        by_word.setdefault(w,(h,z))
        if len(by_word)==40:break
    bill['rivals']+=len(by_word)
    return by_word

def coverage(g,d):
    counts=Counter()
    for w,_ in d:
        q=0
        for a in w:
            counts[q,a]+=1
            q=g[q][a]
    def score(w):
        q=0
        edges=set()
        for a in w:
            edges.add((q,a))
            q=g[q][a]
        return sum(1/(1+counts[e]) for e in sorted(edges))
    return score

def request(m,d,key,arm,bill):
    seed='new/'+key
    rng=Random(seed)
    options=[tuple(rng.choices(range(4),k=10)) for _ in range(128)]
    others={} if arm=='cheap' else alternatives(m,d,seed,bill)
    for w in others:
        options.append(w+tuple(rng.choices(range(4),k=10-len(w))))
    value=coverage(m[0],d)
    rivals=[m,*others.values()]
    def utility(w):
        p=Counter(tuple(predict(q,w)) for q in rivals)
        return len(rivals)**2-sum(n*n for n in p.values())
    cov=[value(w) for w in options]
    diff=[utility(w) for w in options] if arm=='challenge' else [0]*len(options)
    bill['option_steps']+=len(options)*10
    bill['forecast_steps']+=(len(options) if arm=='challenge' else 1)*10*len(rivals)
    win=max(range(len(options)),key=lambda i:(diff[i],cov[i]))
    w=options[win]
    return dict(word=w,options=digest(options),pool=rivals,witness=list(others),
                pred=[predict(q,w) for q in rivals],index=win,coverage=cov,disagreement=diff,
                observed=digest(d))

def run(first,ask,seed,arm):
    start=process_time_ns()
    past=History()
    d=list(first)
    for w,y in d:past.learn(w,y)
    events=[]
    for i in range(8):
        key=f'continuations/{seed}/{i}'
        m=propose(past,key)[0]
        before=request(m,d,key,arm,past.bill)
        stamp=digest(before)
        w=before['word']
        y=ask(w)
        assert digest(before)==stamp
        past.learn(w,y)
        d.append((w,y))
        events.append(dict(before=before,stamp=stamp))
    g=propose(past,f'continuations/{seed}/8')[0][0]
    edits,graphs,edge=build(dict(graph=[[0]*4],labels=[0]),g,d)
    program=deploy(g,d)
    return dict(data=d,events=events,graphs=graphs,edits=edits,edge=edge,program=program,
                states=len(g),bill=dict(past.bill,cpu_ns=process_time_ns()-start))
