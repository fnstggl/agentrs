"""Synthetic arbitration process, independent of induction and the D01 compiler."""
from random import Random
from .interface import NATURAL, valid

CASES = ('Keep','Invert','Route','Leader','Appeal')


def world(g,k):
    if k not in CASES:
        raise ValueError(k)
    r = Random(g)
    votes = [[0]+r.sample(range(1,25),24) for _ in range(4)]
    f,m = r.choice((3,8,15)),r.choice((3,8,15))
    flipped = r.getrandbits(1)
    if k in CASES[:2]:
        ranks = [NATURAL.copy()]
        flipped = int(k=='Invert')
    elif k=='Route':
        ranks = votes[:1]
    else:
        ranks = votes[1:]
    return k=='Appeal',ranks,f,m,flipped


def events(appeal,ranks,word):
    def beats(a,b):
        return sum(r[a]>r[b] for r in ranks)>len(ranks)//2
    leader = prev = word[0]
    out = []
    for c in word[1:]:
        accept = c!=leader and (beats(c,leader) or (appeal and beats(c,prev)))
        if accept:
            leader = c
        prev = c
        out.append(int(accept))
    return out


def rates(env,w):
    a,v,f,m,flip = env
    p = [100-m if z else f for z in events(a,v,w)]
    return [100-x for x in p] if flip else p


def meter(env,seed,limit=32):
    r = Random(seed)
    n = 0
    def ask(w):
        nonlocal n
        valid(w)
        if n>=limit:
            raise ValueError('trace limit')
        n += 1
        return [int(r.random()<p/100) for p in rates(env,w)]
    return ask


def goals(g):
    r = Random(g+200000)
    x = []
    for j in range(128):
        choices = range(1,25) if j<64 else r.sample(range(1,25),6)
        x.append([r.choice(choices) for _ in range(25)])
    return x
