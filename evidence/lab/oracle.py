"""Grading-side value bounds conditional on a declared finite prior.
No true index enters the planner. Equal weights, duplicates permitted deliberately.
"""
from collections import defaultdict
from functools import lru_cache
from .schema import require
from .worlds.bench import Console,READ,HOME,STOP,press


def support(ws):
    unseen=set(range(64)).difference(*(set(w.rows) for w in ws))
    diff={x for x in unseen if len({w.correct(x) for w in ws})>1}
    return tuple(sorted(diff or unseen))


def opt(scores):
    value=max(scores.values())
    return value,{k for k,v in scores.items() if abs(value-v)<1e-10}


def plan(worlds,horizon,domain=None):
    """Exact public history DP. Stop is free and implicit at exhaustion."""
    ws=tuple(worlds)
    require(ws and 0<=horizon<=16 and len({Console(w,horizon).reset() for w in ws})==1)
    domain=support(ws) if domain is None else tuple(sorted(set(domain)-set(ws[0].rows)))
    require(all(type(x) is int and 0<=x<64 for x in domain))
    require(len(domain)>horizon//2)
    prices=ws[0].fees
    response=tuple(tuple(w.correct(x) for x in domain) for w in ws)
    positions=tuple(tuple(w.position(m) for m in range(64)) for w in ws)
    lights=tuple(tuple(w.lamps(x) for x in range(64)) for w in ws)

    @lru_cache(None)
    def quality(group,seen):
        js=[i for i,x in enumerate(domain) if not (seen>>x)&1]
        correct=0
        for j in js:
            ones=sum(response[t][j] for t in group)
            correct+=max(ones,len(group)-ones)
        return correct/(len(js)*len(group))

    @lru_cache(None)
    def solve(group,m,left,seen):
        now=quality(group,seen)
        if not left:
            return now,{STOP}
        scores={STOP:now}
        if now==1. and min(prices)>0:
            return now,{STOP}
        for j in range(8):
            action=press(j) if j<6 else READ if j==6 else HOME
            cost=prices[0 if j<6 else j-5]/1000
            if 1-cost<now-1e-12:
                continue
            nxt=m^(1<<j) if j<6 else m if j==6 else 0
            groups=defaultdict(list)
            for t in group:
                x=positions[t][nxt]
                reply=lights[t][x] if j==6 else ()
                groups[(x,reply)].append(t)
            total=0.
            for (x,_),g in groups.items():
                new=seen|1<<x if j==6 and x in domain else seen
                total+=len(g)*solve(tuple(g),nxt,left-1,new)[0]
            scores[action]=total/len(group)-cost
        return opt(scores)
    return solve(tuple(range(len(ws))),0,horizon,0)


def tree(worlds,horizon):
    """Independent small-horizon check through actual host transitions.
    Copy every branch before stepping. No memoization.
    """
    require(0<=horizon<=3)
    from copy import copy
    xs=set(support(worlds))
    boxes=[Console(w,horizon) for w in worlds]
    require(boxes and len({b.reset() for b in boxes})==1)

    def visit(pool):
        unseen=xs-pool[0].observed
        score=0
        for x in unseen:
            n=sum(b.w.correct(x)==0 for b in pool)
            score+=max(n,len(pool)-n)
        values={STOP:score/(len(unseen)*len(pool))}
        for action in pool[0].view.legal:
            if action==STOP:
                continue
            by=defaultdict(list)
            for b in pool:
                q=copy(b)
                q.observed=b.observed.copy()
                reply,price=q.step(action)
                by[reply].append(q)
            values[action]=sum(len(g)*visit(g)[0] for g in by.values())/len(pool)-price/1000
        return opt(values)
    return visit(boxes)
