"""Independent fixed-policy transcript and bounded witness control reconstruction."""
from collections import Counter, deque
from random import Random

import numpy as np

from morphism.review import reader as r

TAPES = Random(491367).sample(range(2_000_000,3_000_000),128)


def plain(row,key='cpu'):
    r.check(0<=row[key]<10**14,'time')
    return {k:v for k,v in row.items() if k!=key}


def compatible(base,paid):
    g = base['graph']
    return r.matches(g,r.refit(g,paid),paid)


def witness(base,paid,limit):
    # Six FIFO queues give cost order with insertion-order ties.
    g,lights = base['graph'],tuple(base['labels'])
    if compatible(base,paid):
        return [g],dict(steps=sum(len(w) for w,y in paid),attempted=1,solutions=1,unchanged=1)
    prefixes = {}
    for w,y in paid:
        for t,v in enumerate(y):
            p = tuple(w[:t])
            r.check(prefixes.setdefault(p,v)==v,'inconsistent response')
    order = sorted(prefixes,key=lambda p:(len(p),p))
    index = {p:i for i,p in enumerate(order)}
    tree = [(index[p[:-1]],p[-1],prefixes[p]) for p in order[1:]]
    origin = tuple(sum(g,[]))
    visited = set()
    queues = [deque() for _ in range(6)]
    bill = Counter()
    n = len(g)
    def push(flat,clone,edited):
        bill['attempted'] += 1
        item = (flat,clone)
        if item in visited:
            bill['duplicate'] += 1
        else:
            visited.add(item)
            queues[len(edited)+int(clone!=None)].append((flat,clone,edited))
    push(origin,None,())
    solutions = []
    last = 5
    while bill['expanded']<limit and len(solutions)<32:
        cost = next((i for i,q in enumerate(queues) if q),None)
        if cost is None:
            break
        bill['expanded'] += 1
        flat,clone,edits = queues[cost].popleft()
        if cost>last:
            break
        labels = lights if clone is None else lights+(lights[clone],)
        trace = [0]
        for source,a,y in tree:
            v = flat[trace[source]*4+a]
            if labels[v]!=y:
                break
            trace.append(v)
        else:
            bill['steps'] += len(tree)
            if not solutions:
                last = min(last,cost+1)
                bill['best_cost'] = cost
            solutions.append([list(flat[j:j+4]) for j in range(0,len(flat),4)])
            continue
        bill['steps'] += len(trace)
        if cost>=last:
            continue
        seen = set()
        t = len(trace)
        while t:
            t,a,y = tree[t-1]
            loc = 4*trace[t]+a
            if (loc,y) in seen or loc in edits:
                continue
            seen.add((loc,y))
            for k,level in enumerate(labels):
                if level!=y:
                    continue
                if flat[loc]!=k:
                    push(flat[:loc]+(k,)+flat[loc+1:],clone,edits+(loc,))
                if clone is None and cost+2<=last:
                    push(flat[:loc]+(n,)+flat[loc+1:]+tuple(g[k]),k,edits+(loc,))
    bill.update(solutions=len(solutions),unvisited=sum(map(len,queues)),
                capped=int(bill['expanded']>=limit))
    if not solutions:
        bill['fallback'] += 1
        solutions = [g]
    return solutions,dict(bill)


def separate(m,h,bill):
    g,y = m
    f,z = h
    layer,seen = [(0,0,())],{(0,0)}
    for _ in range(6):
        following = []
        for s,t,p in layer:
            for a in range(4):
                v,u = g[s][a],f[t][a]
                bill['pair_edges'] += 1
                if y[v]!=z[u]:
                    return p+(a,)
                if (v,u) not in seen:
                    following.append((v,u,p+(a,)))
                    seen.add((v,u))
        layer = following


def transitions(g,w):
    previous,state = -1,0
    for c in w:
        edge = 4*state+c
        yield previous,edge
        previous,state = edge,g[state][c]


def turn(models,visits,used,code,bill):
    rng = Random(code)
    elite = []
    for h in models[1:]:
        p = separate(models[0],h,bill)
        if p is None:
            continue
        w = p+tuple(rng.randrange(4) for _ in range(6-len(p)))
        if w not in used and w not in elite:
            elite.append(w)
            if len(elite)==12:
                break
    random = []
    rng = Random(7261*code+14)
    while len(random)<24:
        w = tuple(rng.randrange(4) for _ in range(6))
        if w not in random and w not in used:
            random.append(w)
    menu = (elite+[w for w in random if w not in elite])[:24]
    n = len(models)
    scores,forecasts = [],[]
    for w in menu:
        predictions = [r.observe(g,y,w) for g,y in models]
        classes = Counter(map(tuple,predictions))
        disagree = 1.-sum((q/n)**2 for q in classes.values())
        pairs = dict.fromkeys(transitions(models[0][0],w))
        novelty = 0.
        for pair in pairs:
            novelty += 1./(1+visits[pair])
        novelty /= 6
        scores.append(float(np.array([0,1,0,0,.01,0,0])@np.array(
            [0,disagree,0,0,novelty,0,0]))-.001)
        forecasts.append(predictions)
    bill.update(forecasts=n*24,probe_steps=n*144)
    scores.append(0.)
    return menu,len(elite),scores,forecasts,random[0]


def historical(base,target,tape):
    # Only this function knows the target. Each new response follows a choice.
    def response(w):
        return [list(w),r.observe(target['graph'],target['labels'],w)]
    def existing(length,n):
        ids = Random((tape+5)*100+length).sample(range(4**length),n)
        return [response([(x//4**j)%4 for j in range(length)]) for x in ids]
    paid = existing(5,8)
    bill = Counter(searches=5)
    used = set()
    events = []
    stopped = False
    for k in range(8):
        if k%2==0:
            graphs,stats = witness(base,paid,3000)
            bill.update(stats)
            models = []
            for g in graphs:
                if not any(old==g for old,_ in models):
                    models.append((g,r.refit(g,paid)))
            visits = Counter(pair for w,y in paid for pair in transitions(graphs[0],w))
            bill['hypotheses'] += len(models)
            if k==0:
                initial = graphs[0]
        menu,made,scores,preds,passive = turn(models,visits,used,100*tape+k,bill)
        top = max(scores)
        stopped |= top==0
        j = -1 if stopped else scores.index(top)
        if stopped:
            bill.update(forecasts=24,probe_steps=144)
            choice = passive
            out = [r.observe(g,y,choice) for g,y in models]
        else:
            choice,out = menu[j],preds[j]
        receipt = r.sha([paid,menu,scores,out])
        events.append(dict(forecast=out[0],generated=made,j=j,receipt=receipt,top=top,
            votes=len(set(map(tuple,out))),w=list(choice),other=next((v for v in out if v!=out[0]),None)))
        paid.append(response(choice))
        used.add(choice)
        bill.update(letters=6,fee=1,active=int(not stopped),passive=int(stopped))
    best,stats = witness(base,paid,3000)
    bill.update(stats)
    return paid+existing(7,16),dict(initial=initial,graph=best[0],events=events,bill=dict(bill))
