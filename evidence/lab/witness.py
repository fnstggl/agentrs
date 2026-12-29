"""Bounded search for transition programs that survive observed counterexamples.

Assumes deterministic lamps. Search transfers the source lamp alphabet as a
hypothesis. Release all lamps on export. No generator, examiner or target access.
"""
from collections import Counter
from heapq import heappop, heappush
from itertools import count
from .graph import check
from .retain import build,replay


def trace_tree(rows):
    labels={}
    for w,y in rows:
        check(len(y)==len(w)+1)
        for i,v in enumerate(y):
            key=tuple(w[:i])
            check(labels.setdefault(key,v)==v)
    order=sorted(labels,key=lambda t:(len(t),t))
    pos={w:i for i,w in enumerate(order)}
    return [(pos[w[:-1]],w[-1],labels[w]) for w in order[1:]],labels[()]


def explain(t,lamps,tree,bill):
    # Breadth first. Return one observed failure and all editable causes.
    states=[0]
    for i,(p,a,y) in enumerate(tree,1):
        link=4*states[p]+a
        v=t[link]
        if lamps[v]!=y:
            bill['steps']+=i
            trail=[(link,y)]
            while p:
                p,a,y=tree[p-1]
                trail.append((4*states[p]+a,y))
            return trail
        states.append(v)
    bill['steps']+=len(tree)
    return []


def possible_labels(g,records):
    seen={}
    for w,y in records:
        s=0
        seen[0]=y[0]
        for a,v in zip(w,y[1:]):
            s=g[s][a]
            if seen.setdefault(s,v)!=v:
                return False
    return True


def table(flat):
    return [list(flat[j:j+4]) for j in range(0,len(flat),4)]


def solve(base,rows,prior=(),limit=3000,width=32,maxcost=5):
    """Reuse past explanations as proposals. Recheck every returned solution.
    Each binding costs one, each newly allocated state one. Copies inherit
    an existing successor row but can subsequently diverge.
    """
    graph=base['graph']
    origin=tuple(sum(graph,[]))
    n=len(graph)
    labels=tuple(base['labels'])
    bill=Counter()
    tree,first=trace_tree(rows)
    # The source with a free output refit dominates any change if consistent.
    if possible_labels(graph,rows):
        return graph,[],dict(unchanged=1,solutions=1,attempted=1,steps=sum(len(w) for w,_ in rows))
    check(first==labels[0])
    cache=set()
    queue=[]
    serial=count()
    def push(flat,clone,bound):
        bill['attempted']+=1
        key=flat,clone
        if key in cache:
            bill['duplicate']+=1
            return
        cache.add(key)
        heappush(queue,(len(bound)+int(clone>=0),next(serial),flat,clone,bound))
    for past,clone in prior:
        parent=origin if clone<0 else origin+origin[4*clone:4*clone+4]
        bound=tuple(i for i,(u,v) in enumerate(zip(parent,past)) if u!=v)
        push(past,clone,bound)
    push(origin,-1,())
    solutions=[]
    while queue and bill['expanded']<limit and len(solutions)<width:
        cost,_,flat,clone,bound=heappop(queue)
        bill['expanded']+=1
        if cost>maxcost:
            break
        lamps=labels if clone<0 else labels+(labels[clone],)
        trail=explain(flat,lamps,tree,bill)
        if not trail:
            solutions.append((flat,clone))
            if len(solutions)==1:
                bill['best_cost']=cost
                maxcost=min(maxcost,cost+1)
            continue
        if cost>=maxcost:
            continue
        # Any consistent completion must differ somewhere on this path.
        # Each transition is written once on a given search branch.
        for loc,want in dict.fromkeys(trail):
            if loc in bound:
                continue
            new=bound+(loc,)
            for v,light in enumerate(lamps):
                if light!=want:
                    continue
                if v!=flat[loc]:
                    push(flat[:loc]+(v,)+flat[loc+1:],clone,new)
                if clone<0 and cost+2<=maxcost:
                    push(flat[:loc]+(n,)+flat[loc+1:]+origin[4*v:4*v+4],v,new)
    bill.update(solutions=len(solutions),unvisited=len(queue),capped=int(bill['expanded']>=limit))
    if not solutions:
        bill['fallback']+=1
        return graph,[],dict(bill)
    t=table(solutions[0][0])
    check(replay(base,build(base,t))==t and possible_labels(t,rows))
    return t,solutions,dict(bill)
