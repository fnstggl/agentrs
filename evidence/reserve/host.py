"""Examiner. Simultaneous placement by augmenting paths on each surviving bench set."""
from random import Random
from itertools import combinations
from .port import ORIGINAL,request,program

NAMES = ('Keep','Recode','Route','Reserve','Fill')


def world(g,k):
    r = Random(g)
    single = [[r.randrange(10)] for _ in range(24)]
    pairs = [list(v) for v in r.sample(list(combinations(range(10),2)),24)]
    flip = r.getrandbits(1)
    if k in NAMES[:2]:
        return 'single',[v.copy() for v in ORIGINAL],int(k=='Recode')
    if k=='Route':
        return 'single',single,flip
    if k not in NAMES[-2:]:
        raise ValueError(k)
    return k.lower(),pairs,flip


def place(items,absent):
    occupant = [-1]*10
    def assign(i,visited):
        for bench in items[i]:
            if bench==absent or visited[bench]:
                continue
            visited[bench] = True
            other = occupant[bench]
            if other<0 or assign(other,visited):
                occupant[bench] = i
                return True
        return False
    return all(assign(i,[False]*10) for i in range(len(items)))


def evaluate(env,w):
    kind,jobs,flip = env
    tests = range(10) if kind=='reserve' else (-1,)
    admitted,answer = [],[]
    for c in w:
        ok = False
        if c and len(admitted)<10-int(kind=='reserve'):
            items = admitted+[jobs[c-1]]
            ok = all(place(items,k) for k in tests)
            if ok:
                admitted = items
        answer.append(int(ok)^flip)
    return answer


def device(env):
    program(*env[:2])
    count = 0
    def buy(w):
        nonlocal count
        request(w)
        if count>=32:
            raise ValueError('capacity')
        count += 1
        return evaluate(env,w)
    return buy


def goals(g):
    r = Random(g+200000)
    result = []
    for i in range(128):
        pool = range(1,25) if i<64 else r.sample(range(1,25),7)
        result.append([r.choice(pool) for _ in range(24)])
    return result
