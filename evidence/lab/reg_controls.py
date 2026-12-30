"""Fixed bank and observable transition alternatives. No access to the host."""
from itertools import combinations,permutations
from collections import Counter,defaultdict
from .registers import BASE,rank


def bank(blocks,bill):
    masks=[tuple(1 if x==a else 2 if x==b else 0 for x in range(16))
           for a,b in permutations(range(16),2)]
    library=[(),BASE]+[(m,) for m in masks]+list(combinations(masks,2))
    best=float('inf')
    for i in range(0,len(library),2048):
        chunk=library[i:i+2048]
        order,s,_=rank(chunk,blocks,bill)
        j=order[0]
        if s[j]<best:
            best,chosen=s[j],chunk[j]
    return chosen


def markov(data):
    # Learn the state machine in which the last reported label IS the state.
    # Back off to persistence on unseen transitions, or symbol mode on reset.
    counts=defaultdict(Counter)
    by_input=defaultdict(Counter)
    for w,ys in data:
        prev=4
        for a,y in zip(w,ys,strict=True):
            counts[prev,a][y]+=1
            by_input[a][y]+=1
            prev=y
    def dest(p,x):
        votes=counts[p,x]
        if not votes:
            if p!=4:
                return p
            votes=by_input[x]
        return max(range(4),key=lambda y:votes[y])
    return [[dest(p,x) for x in range(16)] for p in range(5)]


def last(table,w):
    y=4
    for x in w:
        y=table[y][x]
    return y
