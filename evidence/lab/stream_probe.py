"""Post hoc identifiability diagnostic. No targets, host imports or rows 17-32.
Each supplied graph was independently frozen at 16. Propose one extra word.
"""
import json, sys
from collections import Counter, deque
from pathlib import Path
from random import Random
from time import process_time_ns
from .stream_synth import distinguish,fit,walk
from .run import digest

ORDER=('live','wide','timed','batch','shuffle','library','flat_wide','flat','merge','source')


def edits(graph):
    # Vary a transition or its incoming context. A cloned row can also
    # reference itself, so this includes changes in the duration of a state.
    n=len(graph)
    for i,row in enumerate(graph):
        for a,old in enumerate(row):
            for dst in range(n):
                if dst!=old:
                    t=[r[:] for r in graph]
                    t[i][a]=dst
                    yield ['redirect',i,a,dst],t
            for b,old2 in enumerate(graph[old]):
                for dst in range(n+1):
                    if dst!=old2:
                        t=[r[:] for r in graph]+[graph[old][:]]
                        t[i][a]=n
                        t[-1][b]=dst
                        yield ['split',i,a,b,dst],t


def key(t,y):
    # Canonicalize by partition refinement then reachable breadth-first order.
    c=list(y)
    while True:
        lookup={}
        d=[lookup.setdefault((c[i],*(c[s] for s in row)),len(lookup)) for i,row in enumerate(t)]
        if d==c:
            break
        c=d
    todo=[0]
    ids={c[0]:0}
    signature=[]
    for i in todo:
        row=[y[i]]
        for j in t[i]:
            if c[j] not in ids:
                ids[c[j]]=len(todo)
                todo.append(j)
            row.append(ids[c[j]])
        signature.append(tuple(row))
    return tuple(signature)


def predict(m,w):
    t,y=m
    return tuple(y[i] for i in walk(t,w))


def pool(tables,rows,work):
    seen=set()
    options=[]
    def add(op,t):
        work['attempted']+=1
        m=(t,fit(t,rows))
        if any(list(predict(m,w))!=z for w,z in rows):
            work['inconsistent']+=1
            return
        sig=key(*m)
        if sig in seen:
            work['duplicate']+=1
            return
        seen.add(sig)
        options.append((op,m))
    for arm in ORDER:
        add([arm],tables[arm])
    for op,t in edits(tables['live']):
        add(op,t)
    if not options:
        work['fallback']+=1
        t=tables['live']
        options=[(['live'],(t,fit(t,rows)))]
    return options


def question(tables,rows,seed):
    work=Counter()
    assert len(rows)==16
    models=pool(tables,rows,work)
    rng=Random(f'probe/{seed}')
    def random_tail(start=()):
        while True:
            w=start+tuple(rng.choices(range(4),k=10-len(start)))
            if all(w!=tuple(x) for x,_ in rows):
                return w
            if len(start)==10:
                raise ValueError('duplicate separating word')
    neutral=random_tail()
    offers=[neutral]
    default=models[0][1]
    for _,m in models[1:]:
        prefix=distinguish(default,m,work)
        if prefix:
            offers.append(random_tail(prefix))
    def forecasts(w):
        work['forecast_steps']+=10*len(models)
        return [predict(m,w) for _,m in models]
    def value(w):
        z=forecasts(w)
        # Prefer separating the incumbent from many rivals, then separate
        # rivals from each other. No correctness information is available.
        return sum(p!=z[0] for p in z),-sum(v*v for v in Counter(z).values())
    chosen=max(dict.fromkeys(offers),key=value)
    return dict(options=[x for x,m in models],identity=digest([m for _,m in models]),
                active=[chosen,forecasts(chosen)],random=[neutral,forecasts(neutral)],
                offers=len(set(offers)),bill=dict(work))


def cases(path):
    for h in range(8):
        with (Path(path)/f'panel{h}.jsonl').open() as f:
            for j,r in enumerate(list(map(json.loads,f))[1:-1]):
                assert r['seed']==12000000+100*h+j//4
                yield r['seed'],r['kind'],{k:r['graphs'][k] for k in ORDER},r['data'][:16]


if __name__=='__main__':
    for seed,kind,g,d in cases(sys.argv[1]):
        start=process_time_ns()
        q=question(g,d,seed)
        q.update(seed=seed,kind=kind,cpu_ns=process_time_ns()-start)
        print(json.dumps(q,separators=(',',':')),flush=True)
