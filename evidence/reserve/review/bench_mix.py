"""Independent Mix checks with co-occurrences computed from exposure bitsets."""
from functools import lru_cache
from itertools import combinations
from math import comb
from random import Random

if __package__:
    from . import hall as h
else:
    import hall as h


def mode(x,y):
    if len(x)==2:
        return 'initial',tuple(range(1,11))
    sign = y[0][0]
    if y[2][1]!=sign:
        return 'double',()
    # Third word has four doubled requests, followed by six single requests.
    first = [0,2,4,6,8,9,10,11,12,13]
    failed = [i for i,j in enumerate(first,1) if y[2][j]==sign]
    if not failed:
        return 'single',()
    e = failed[0]
    if len(x)==3:
        return 'exchange',(e,*range(1,e))
    blocked = [u for u in range(1,e) if y[3][u]==sign]
    h.check(len(blocked)==1,'one circuit witness')
    if len(x)==4:
        return 'check',(e,blocked[0])
    return ('single' if y[4][1]==sign else 'forest'),()


@lru_cache(None)
def permutations(n):
    rng = Random(923701+n)
    choices = []
    for _ in range(64):
        remain = list(h.CLASSES)
        trial = []
        while remain:
            j = rng.randrange(len(remain))
            trial.append(remain[j])
            remain[j] = remain[-1]
            remain.pop()
        choices.append(trial)
    return choices


@lru_cache(4096)
def balance(previous,stage,forced):
    n = len(previous)+2
    twice = stage in ('initial','double')
    early,total = (4,10) if twice else (8,14)
    history = [0]*25
    front = [0]*25
    cost = 0
    for j,word in enumerate(previous):
        roles = list(dict.fromkeys(word))
        h.check(len(roles) in (10,14),'order width')
        boundary = 4 if len(roles)==10 else 8
        cost += comb(len(roles),2)
        for i,u in enumerate(roles):
            history[u] |= 1<<j
            if i<boundary:
                front[u] |= 1<<j
    def proposal(draw):
        position = {a:i for i,a in enumerate(draw) if a not in forced}
        chosen = sorted(position,key=lambda i:(history[i].bit_count(),position[i]))
        chosen = chosen[:total-len(forced)]
        start = sorted(chosen,key=lambda i:(front[i].bit_count(),position[i]))
        start = start[:max(0,early-len(forced))]
        tail = sorted(set(chosen)-set(start),key=position.__getitem__)
        seq = [*forced,*start,*tail]
        amount = sum((history[i]&history[j]).bit_count() for i,j in combinations(seq,2))
        amount += 2*sum((front[i]&front[j]).bit_count() for i,j in combinations(seq[:early],2))
        return amount,seq
    if n==2:
        penalty,leaders = None,list(forced)
    else:
        penalty,leaders = min(map(proposal,permutations(n)),key=lambda t:t[0])
    words = [v for i,v in enumerate(leaders) for _ in range(1+int(twice and i<4))]
    count = 64*int(n>2)
    return words,dict(n=n,step=stage,forced=forced,candidates=count,penalty=penalty,
          history_pairs=cost,scored_pairs=count*comb(total,2),actions=16,requests=1,
          resets=1,tokens=14,fields=14,replies=14)


def replay(x,y,n):
    return balance(tuple(map(tuple,x[2:n])),*mode(x[:n],y[:n]))
