"""Alternative generation and scoring arithmetic from the arbitration plan."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
from random import Random

ROLES = tuple(range(25))
CLOCKS = (16,32)
LEVELS = (3,8,15)
CASES = ('Keep','Invert','Route','Leader','Appeal')
GROUPS = tuple(range(375500,375508))
KEYS = tuple(itertools.product(GROUPS,CASES))
PAIRS = tuple(itertools.combinations(ROLES[1:],2))
OPEN = [[0]*9,[0]+[1]*8]


def check(ok, name):
    if not ok:
        raise ValueError(name)


def canonical(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(x if type(x) is bytes else canonical(x)).hexdigest()


def same(x,y,name):
    check(canonical(x)==canonical(y),name)


def read(root,stem):
    data = gzip.decompress((Path(root)/(stem+'.json.gz')).read_bytes())
    rows = json.loads(data)
    check(data==canonical(rows),'canonical archive')
    check([(r['g'],r['k']) for r in rows]==list(KEYS),'membership')
    return dict(zip(KEYS,rows))


def sample(gen,n):
    # CPython uses rejection for small samples from 24, pool replacement for larger ones.
    choices = list(ROLES[1:])
    out = []
    if n<=5:
        while len(out)<n:
            a = 1+gen.randrange(24)
            if a not in out:
                out.append(a)
        return out
    for _ in range(n):
        index = gen.randrange(len(choices))
        out.append(choices[index])
        choices[index] = choices[-1]
        choices.pop()
    return out


@lru_cache(None)
def world(g,k):
    check(g in GROUPS and k in CASES,'development group')
    r = Random(g)
    orders = tuple((0,*sample(r,24)) for _ in range(4))
    levels = (LEVELS[r.randrange(3)],100-LEVELS[r.randrange(3)])
    flip = bool(r.getrandbits(1))
    if k in CASES[:2]:
        flip = k=='Invert'
    if flip:
        levels = tuple(100-u for u in levels)
    preferences = (ROLES,) if k in CASES[:2] else orders[:1] if k=='Route' else orders[1:]
    return k=='Appeal',preferences,levels


def ranks(v):
    check(type(v) in (tuple,list) and len(v) in (1,3),'one or three priority lists')
    for t in v:
        check(type(t) in (tuple,list) and len(t)==25 and all(type(p) is int for p in t)
              and t[0]==0 and tuple(sorted(t))==ROLES,'ranking')
    return tuple(tuple(t) for t in v)


@lru_cache(1536)
def tournament(v):
    # Form the sets of losers from low to high priority in each ranking.
    # A three-way majority is the union of the pairwise intersections.
    losers = []
    for order in v:
        below = 0
        mask = [0]*25
        for i in sorted(ROLES,key=order.__getitem__):
            mask[i] = below
            below |= 1<<i
        losers.append(mask)
    if len(v)==1:
        return tuple(losers[0])
    return tuple((a&b)|(b&c)|(c&a) for a,b,c in zip(*losers))


def word_format(x,width):
    check(type(x) is list and all(type(w) is list and len(w)==width
          and all(type(c) is int and c in ROLES for c in w) for w in x),'symbol stream')


def signals(x,allow,preferences,visits=None):
    check(type(allow) is bool,'appeals')
    wins = tournament(ranks(preferences))
    output = bytearray()
    for w in x:
        high = w[0]
        for old,new in zip(w,w[1:]):
            hit = new!=high and bool(wins[new] & (1<<high))
            appeal = not hit and allow and new!=high and bool(wins[new] & (1<<old))
            if visits is not None:
                visits(high,old,new,hit,appeal)
            won = hit or appeal
            output.append(won)
            if won:
                high = new
    return bytes(output)


def separate(left,right):
    # A word of at most three nonidle symbols witnesses each inequivalence.
    u,v = tournament(ranks(left[1])),tournament(ranks(right[1]))
    if u!=v:
        return next([i,j] for i,j in PAIRS if (u[i]^v[i]) & (1<<j))
    if left[0]==right[0]:
        return None
    for i in ROLES[1:]:
        lower = [j for j in ROLES[1:] if u[i] & (1<<j)]
        if len(lower)>=2:
            a,b = lower[:2]
            return [i,b,a] if u[a] & (1<<b) else [i,a,b]
    raise ValueError('impossible tournament')


def differences(left,right):
    w = separate(left,right)
    if w:
        check(signals([w],*left)!=signals([w],*right),'distinguishing witness')
    a,b = (tournament(ranks(t[1])) for t in (left,right))
    return sum((x^y).bit_count() for x,y in zip(a,b))//2,bool(w)


@lru_cache(None)
def goals(g):
    r = Random(g+200000)
    x = []
    for i in range(128):
        pool = ROLES[1:] if i<64 else sample(r,6)
        x.append([pool[r.randrange(len(pool))] for _ in range(25)])
    return x


def prices(g,k,x):
    allow,order,levels = world(g,k)
    return bytes(levels[b] for b in signals(x,allow,order))


def flatten(x):
    return [v for row in x for v in row]


def noisy(g,k,x):
    levels = prices(g,k,x)
    r = Random(g+100000)
    labels = []
    for u in levels:
        a,b = r.random().as_integer_ratio()
        labels.append(int(100*a < u*b))
    return [labels[i:i+8] for i in range(0,len(labels),8)]


@lru_cache(8192)
def posterior(counts):
    odds = []
    # Counts are integers for (z,y) ordered as 00,01,10,11.
    for f,m,flip in itertools.product(LEVELS,LEVELS,(0,1)):
        u,v = (100-f,m) if flip else (f,100-m)
        mass = math.prod(a**b for a,b in zip((100-u,u,100-v,v),counts))
        odds.append((mass,u,v))
    return tuple(Fraction(sum(row[0]*row[i] for row in odds),100*sum(row[0] for row in odds))
                 for i in (1,2))


def calibration(z,y):
    c = Counter(zip(z,y,strict=True))
    check(set(c)<=set(itertools.product(range(2),repeat=2)),'binary outputs')
    return posterior(tuple(c[i,j] for i,j in itertools.product(range(2),repeat=2)))


def quality(head,z,p):
    check(len(z)==len(p)==3072 and max(z)<=1,'score support')
    def q(i,j,inv=False):
        pairs = Counter(zip(z[i:j],p[i:j]))
        return 1-sum(n*(head[b]-Fraction(100-u if inv else u,100))**2
                     for (b,u),n in pairs.items())/(j-i)
    full,subset = q(0,1536),q(1536,3072)
    return dict(q=(full+subset)/2,full=full,subset=subset,inverse=q(0,3072,True))
