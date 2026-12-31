"""All 1,023 nonempty bench constraints and finite disagreement witnesses."""
from functools import lru_cache
from itertools import combinations
from random import Random

BENCHES = tuple(range(10))
CLASSES = tuple(range(1,25))
PAIRS = tuple(combinations(BENCHES,2))
CASES = ('Keep','Recode','Route','Reserve','Fill')
GROUPS = tuple(range(388700,388708))
KEYS = tuple((g,k) for g in GROUPS for k in CASES)
OPEN = [[0]*14,[1]+[0]*13]


def check(ok,name):
    if not ok:
        raise ValueError(name)


def model(kind,jobs):
    check(kind in ('single','reserve','fill') and type(jobs) in (tuple,list)
          and len(jobs)==24,'law')
    for v in jobs:
        check(type(v) in (tuple,list) and len(v)==(1 if kind=='single' else 2)
              and all(type(n) is int and n in BENCHES for n in v)
              and list(v)==sorted(set(v)),'eligible benches')
    return kind,tuple(tuple(v) for v in jobs)


def masks(m):
    return (0,)+tuple(sum(1<<b for b in pair) for pair in m[1])


def world(g,k):
    check((g,k) in KEYS,'source')
    rng = Random(g)
    route = [[rng.randrange(10)] for _ in CLASSES]
    # CPython's 24 of 45 sample uses tail replacement.
    choices = list(PAIRS)
    selected = []
    for i in CLASSES:
        index = rng.randrange(len(choices))
        selected.append(choices[index])
        choices[index] = choices[-1]
        choices.pop()
    flip = rng.getrandbits(1)
    if k in CASES[:2]:
        return model('single',[[(i-1)%10] for i in CLASSES]),int(k=='Recode')
    return (model('single',route) if k=='Route' else model(k.lower(),selected)),flip


def goals(g):
    rng = Random(g+200000)
    words = []
    for i in range(128):
        support = list(CLASSES)
        if i>=64:
            pool = []
            for _ in range(7):
                idx = rng.randrange(len(support))
                pool.append(support[idx])
                support[idx] = support[-1]
                support.pop()
            support = pool
        words.append([support[rng.randrange(len(support))] for _ in range(24)])
    return words


# Bit j encodes a nonempty subset j of ten benches. Zero is intentionally absent.
CONTAINS = tuple(sum(1<<j for j in range(1,1024) if j&(1<<b)) for b in BENCHES)
SIZE = tuple(sum(1<<j for j in range(1,1024) if j.bit_count()<=t) for t in range(11))


@lru_cache(8192)
def affected(m):
    law,jobs = m
    return (0,)+tuple(CONTAINS[j[0]] & CONTAINS[j[-1]] for j in jobs)


def play(word,m):
    relevant = affected(m)
    tight = list(SIZE[int(m[0]=='reserve'):])
    response = bytearray(len(word))
    for i,token in enumerate(word):
        check(type(token) is int and 0<=token<=24,'token')
        scope = relevant[token]
        if scope and not scope&tight[0]:
            response[i] = 1
            # Ascending order ensures the source of every update is still old.
            for j in range(len(tight)-1):
                tight[j] |= scope & tight[j+1]
    return bytes(response)


@lru_cache(512)
def run(words,m):
    return b''.join(play(w,m) for w in words)


def evaluate(words,m):
    return run(tuple(map(tuple,words)),m)


def display(z,flip):
    return bytes(v^flip for v in z)


def binary(m):
    """First independent columns and each fundamental circuit, via a span dictionary."""
    basis = []
    span = {0:()}
    dependencies = {}
    for token,vector in enumerate(masks(m)[1:],1):
        if vector in span:
            dependencies[token] = span[vector]
        else:
            basis.append(token)
            span.update({k^vector:v+(token,) for k,v in span.items()})
    return tuple(basis),dependencies


def rank_witness(left,right):
    l,u = binary(left)
    r,v = binary(right)
    if l!=r:
        return list(l if play(l,right).count(0) else r)
    for extra in u:
        if u[extra]!=v[extra]:
            a,b = set(u[extra]),set(v[extra])
            # A proper subset span in one basis is independent with the other column.
            return list(v[extra] if b<a else u[extra])+[extra]


def fill_witness(left,right):
    l,r = masks(left),masks(right)
    for i,j in combinations(CLASSES,2):
        if (l[i]==l[j])!=(r[i]==r[j]):
            return [i,i,j]
        if bool(l[i]&l[j])!=bool(r[i]&r[j]):
            return [i,i,j,j]
    for i,j,k in combinations(CLASSES,3):
        if (l[i]!=l[j]!=l[k] and l[i]!=l[k] and l[i]&l[j] and l[i]&l[k] and l[j]&l[k]
                and bool(l[i]&l[j]&l[k])!=bool(r[i]&r[j]&r[k])):
            return [i,i,j,k]


@lru_cache(8192)
def witness(left,right):
    if left==right:
        return None
    if (left[0]=='fill')!=(right[0]=='fill'):
        word = [1,1]
    elif left[0]=='fill':
        word = fill_witness(left,right)
    else:
        word = rank_witness(left,right)
    if word is not None:
        check(len(word)<=11 and play(word,left)!=play(word,right),'distinguishing session')
        return tuple(word)
    return None
