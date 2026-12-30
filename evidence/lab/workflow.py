"""Incremental controller induction from action and display traces.

No task family, role IDs, state count, private graph or grader as inputs.
Each node acquires outgoing edges and a partially observed action signature.
"""
from collections import Counter
from itertools import product
from random import Random
from time import process_time_ns
from math import log, exp
from .stream_synth import choose
from .run import digest

UNSET=(-1,)*4
ALL=tuple(product(range(3),repeat=4))
ROOT=((UNSET,UNSET),)

def encode(source,row):
    """Represent observed moves relative to three demonstrated controls."""
    w,y=row
    g,l=source['graph'],source['labels']
    if sorted(l)!=sorted(set(l)) or len(w)+1!=len(y):
        raise ValueError('bad demonstration')
    return tuple((a,g[l.index(i)][:3].index(l.index(j))) for a,i,j in zip(w,y,y[1:]))

def memory(histories):
    # Observation at a shared prefix followed by four different interventions.
    hist=Counter()
    for b,data in histories:
        seen=set()
        for i in range(0,len(data),4):
            block=data[i:i+4]
            if len({tuple(w[:-1]) for w,y in block})!=1:
                raise ValueError('need a common history')
            m=dict(encode(b,r)[-1] for r in block)
            seen.add(tuple(m[x] for x in range(4)))
        hist.update(seen)
    return [hist[k] for k in ALL]

class Prior:
    def __init__(self,counts,mode='joint'):
        self.order={}
        self.mass={}
        weights=[v+.125 for v in counts]
        total=sum(weights)
        prob={v:w/total for v,w in zip(ALL,weights,strict=True)}
        if mode=='independent':
            from math import prod
            marg=[Counter() for _ in range(4)]
            for v,w in prob.items():
                for a,x in enumerate(v):
                    marg[a][x]+=w
            prob={v:prod(marg[a][x] for a,x in enumerate(v)) for v in ALL}
        if mode=='uniform':
            prob={v:1/len(ALL) for v in ALL}
        for row in product(range(-1,3),repeat=4):
            cand=sorted((v for v in ALL if all(x<0 or v[i]==x for i,x in enumerate(row))),
                        key=lambda v:-prob[v])
            self.order[row]=(cand,[prob[v] for v in cand])
            self.mass[row]=log(sum(self.order[row][1]))

def put(t,i,x):
    return t[:i]+(x,)+t[i+1:]

def extend(pool,rows,prior,bill,width=96,limit=6):
    # A survivor contains all constraints from earlier purchases. When an
    # unvisited address is reached try every existing destination and a new one.
    for seq in rows:
        active=[(m,0,c) for m,c in pool]
        for a,x in seq:
            out=[]
            for m,s,c in active:
                bill['examined']+=1
                links,obs=m[s]
                if links[a]>=0:
                    if obs[a]==x:
                        out.append((m,links[a],c))
                    else:
                        bill['conflicts']+=1
                    continue
                after=put(obs,a,x)
                price=c+prior.mass[obs]-prior.mass[after]
                for t in range(min(len(m)+1,limit)):
                    expand=t==len(m)
                    new=put(m,s,(put(links,a,t),after))
                    if expand:
                        new+=ROOT
                    out.append((new,t,price+2.5*expand))
                    bill['proposed']+=1
            if not out:
                return []
            if len(out)>width:
                bill['pruned']+=len(out)-width
                out.sort(key=lambda r:r[2])
                del out[width:]
            active=out
        pool=sorted(((m,c) for m,s,c in active),key=lambda r:r[1])
    return pool

def finish(m,prior,rng=None):
    ans=[]
    for links,obs in m:
        values,wt=prior.order[obs]
        sig=values[0] if rng is None else rng.choices(values,wt)[0]
        q=tuple(t if t>=0 else 0 if rng is None else rng.randrange(len(m)) for t in links)
        ans.append((q,sig))
    return tuple(ans)

def compile_machine(base,model):
    # Generate only reachable products. Original three displayed states are
    # indexed first. Their mode is the initial mode.
    states=[(0,s) for s in range(3)]
    idx={s:i for i,s in enumerate(states)}
    graph=[]
    for q,s in states:
        links,sig=model[q]
        row=[]
        for a in range(4):
            pair=links[a],base['graph'][s][sig[a]]
            if pair not in idx:
                idx[pair]=len(states)
                states.append(pair)
            row.append(idx[pair])
        graph.append(row)
    return graph,[base['labels'][s] for q,s in states]

def view(program,w):
    g,y=program
    i=0
    out=[y[i]]
    for a in w:
        i=g[i][a]
        out.append(y[i])
    return tuple(out)

def challenge(b,pool,prior,rng,bill):
    # Extend paths to underdetermined branches, then compare with unguided words.
    samples=rng.choices(pool,[exp(.6*(pool[0][1]-c)) for _,c in pool],k=23)
    m=pool[0][0]
    machines=[finish(m,prior)]+[finish(v,prior,rng) for v,c in samples]
    graphs=[compile_machine(b,v) for v in machines]
    routes={0:()}
    todo=[0]
    paths=[]
    for q in todo:
        for a,t in enumerate(m[q][0]):
            w=routes[q]+(a,)
            if t<0:
                paths.append(w)
            elif t not in routes:
                todo.append(t)
                routes[t]=w
    words=[]
    for i in range(48):
        u=rng.choice(paths) if paths and i%2 else ()
        words.append(u+tuple(rng.choices(range(4),k=10-len(u))))
    preds=[[view(g,w) for g in graphs] for w in words]
    x=[]
    for p in preds:
        # Expected distinctions per command and whole-trace disagreement.
        total=len(p)**2
        diversity=lambda col:1-sum(n*n for n in Counter(col).values())/total
        x.append([1.,sum(diversity(col) for col in zip(*p))/10,diversity(p),0.,0.])
    bill.update(probes=len(words),forecasts=len(words)*len(graphs),candidate_models=len(graphs))
    return words,preds,x

def recover(b,records,prior,bill,width,order='chronological'):
    seq=[encode(b,r) for r in records]
    if order=='diverse':
        seq[8:]=sorted(seq[8:],key=lambda r:-len(set(r)))
    pool=extend([(ROOT,0.)],seq,prior,bill,width)
    if not pool:
        bill['empty']+=1
    return pool

def export(b,pool,prior):
    return compile_machine(b,finish(pool[0][0],prior))[0] if pool else b['graph']

def session(b,first,reply,prior,key,mode="live",width=96,archive=None):
    start=process_time_ns()
    bill=Counter()
    b=calibrate(b,first)
    data=list(first)
    pool=recover(b,data,prior,bill,width)
    snap=digest(pool)
    events=[]
    for i in range(8):
        rng=Random(f'wf/{key}/{i}')
        w=tuple(rng.choices(range(4),k=10))
        ev=dict(index=None,predictions=[])
        if pool:
            offers,preds,x=challenge(b,pool,prior,rng,bill)
            j,ev=choose([.01,.5,1.,0.,0.],offers,preds,x,'cut' if mode=='cut' else 'live')
            if mode=='random':
                j=None
                ev['index']=None
                ev['predictions']=[view(compile_machine(b,finish(m,prior)),w) for m,c in pool[:8]]
            if j is not None:
                w=offers[j]
        ev.update(before=digest(pool),prior=digest(data),word=w)
        events.append(ev)
        row=(w,reply(w))
        data.append(row)
        pool=extend(pool,[encode(b,row)],prior,bill,width) if pool else []
        if not pool:
            bill['reopen']+=1
            pool=recover(b,data,prior,bill,width*4,'diverse')
        ev.update(after=digest(pool),size=len(pool))
    g=b['graph'] if consistent_source(b,data) else export(b,pool,prior)
    if not pool and not consistent_source(b,data):
        bill['rescue']+=1
        g=constrained(b,data,prior,bill) or g
    if archive is not None:archive.extend(pool)
    bill['cpu_ns']=process_time_ns()-start
    return dict(data=data,events=events,graph=g,snapshot=snap,
                best=pool[0] if pool else None,bill=dict(bill))

def calibrate(source,first):
    assignment={}
    for w,y in first:
        state=0
        for i,a in enumerate(w):
            if assignment.setdefault(state,y[i])!=y[i]:
                raise ValueError('unstable commissioning')
            state=source['graph'][state][a]
        if assignment.setdefault(state,y[-1])!=y[-1]:
            raise ValueError('unstable commissioning')
    return dict(graph=source['graph'],labels=[assignment[i] for i in range(3)])

def consistent_source(b,rows):
    g,y=b['graph'],b['labels']
    return all(list(view((g,y),w))==list(z) for w,z in rows)

def constrained(b,rows,prior,bill,cap=4096,limit=6):
    """Best-first state unification. Independent of the order of purchase.
    Every bound edge propagates through every occurrence in the transcript.
    The bound includes observed signature surprise plus a cost per extra state.
    """
    from heapq import heappop,heappush
    if consistent_source(b,rows):
        return b['graph']
    seq=[encode(b,r) for r in rows]
    heap=[(0.,ROOT)]
    while heap and bill['popped']<cap:
        _,m=heappop(heap)
        bill['popped']+=1
        obs=[list(row) for _,row in m]
        waiting=Counter()
        bad=False
        for w in seq:
            s=0
            for a,x in w:
                bill['inspected']+=1
                if obs[s][a] not in (-1,x):
                    bad=True
                    break
                obs[s][a]=x
                t=m[s][0][a]
                if t<0:
                    waiting[s,a]+=1
                    break
                s=t
            if bad:
                break
        if bad:
            bill['conflicts']+=1
            continue
        m=tuple((link,tuple(o)) for (link,_),o in zip(m,obs))
        price=2.5*(len(m)-1)-sum(prior.mass[o] for _,o in m)
        if not waiting:
            bill['unexplored']+=len(heap)
            return compile_machine(b,finish(m,prior))[0]
        s,a=min(waiting,key=lambda z:(-waiting[z],z))
        for t in range(min(len(m)+1,limit)):
            links,o=m[s]
            extended=put(m,s,(put(links,a,t),o))
            extra=t==len(m)
            heappush(heap,(price+2.5*extra,extended+ROOT if extra else extended))
            bill['proposals']+=1
    bill['unexplored']+=len(heap)
    bill['exhausted']+=1
    return None

def alternative(b,d,prior,bill,width=96,order='diverse'):
    if consistent_source(b,d):
        return b['graph']
    return export(b,recover(b,d,prior,bill,width,order),prior)
