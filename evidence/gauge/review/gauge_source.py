"""Independent exact monitor, identifiability witnesses and legal purchase protocols."""
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from itertools import product
from pathlib import Path
import gzip
import hashlib
import json
import math
import numpy as np

FOLDER = Path('gauge')
LAWS = ('Keep','Invert','Rewire','Filter','Flux')
BUYERS = ('uniform','cycle','info')
GAINS = (-4,-2,2,4)
OPEN = [[32]*8,[33]*8]
CAL = tuple(product((40,50,60),(-34,34)))
MECHANISMS = ((0,False),(3,False),(4,False),(3,True),(4,True),(0,False))
RELATIVE = np.array([2,1,1,1,1,4])


def check(test,reason):
    if not test:
        raise ValueError(reason)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(obj):
    return hashlib.sha256(obj if isinstance(obj,bytes) else canonical(obj)).hexdigest()


def read(stage):
    raw = gzip.decompress((FOLDER/(stage+'.json.gz')).read_bytes())
    cases = json.loads(raw)
    check([(r['g'],r['k']) for r in cases]==list(product(range(478100,478108),LAWS))
          and canonical(cases)==raw,'case ordering or canonical encoding')
    return cases


def bill(m):
    check(type(m) is int and 0<=m<=32,'prefix size')
    return dict(orders=m,requests=m,resets=m,fields=24*m,replies=8*m,tokens=8*m,actions=10*m)


def cost(fee,limit=None):
    check(set(fee)=={'cpu','wall','kib'} and type(fee['kib']) is int and fee['kib']>0
          and all(math.isfinite(v) and v>=0 for v in fee.values()),'resource record')
    return limit is None or (fee['cpu']<=limit and fee['kib']<=512*1024)


def stream(seed):
    return np.random.Generator(np.random.PCG64(seed))


def hidden(g,k):
    check(k in LAWS,'mechanism')
    rng = stream(g)
    gains = [GAINS[j] for j in rng.integers(4,size=8)]
    rate = 3+int(rng.integers(2))
    a = (40,50,60)[rng.integers(3)]
    b = (34,-34)[rng.integers(2)]
    if k in LAWS[:2]:
        b = 34 if k=='Keep' else -34
        gains = [4]*8
    return tuple(gains+[4]),(rate if k in LAWS[3:] else 0),k=='Flux',a,b


def nearest(x):
    return (-1 if x<0 else 1)*int(abs(x)+Fraction(1,2))


@lru_cache(None)
def step(z,e,r,change):
    # Compute the odds for positive and negative current state. For change
    # evidence condition the transition first, then propagate the old mean.
    if change:
        same = (5+r)*(5+e)
        different = (5-r)*(5-e)
        state = Fraction(z*(same-different),same+different)
    else:
        positive = (160+z*r)*(5+e)
        negative = (160-z*r)*(5-e)
        state = Fraction(32*(positive-negative),positive+negative)
    check(abs(state)<=32,'posterior range')
    return nearest(state)


def legal(w,n=8):
    check(type(w) is list and len(w)==n and all(type(v) is int and 0<=v<36 for v in w),'order')


def states(w,gains,r,flux):
    history = []
    z = 0
    for v in w:
        e = gains[v>>2] if v&1 else -gains[v>>2]
        z = step(z,e,r,flux and bool(v&2))
        history.append(z)
    return history


def reply(env,w,noise):
    legal(w)
    gains,r,flux,a,b = env
    numer = [32*a+b*z for z in states(w,gains,r,flux)]
    return [int(u<p/3200) for u,p in zip(noise,numer,strict=True)]


def possibilities():
    # Legal physical witnesses for exact probabilities, not observed bits.
    rate_keys = {}
    for r in (0,3,4):
        positive = states(OPEN[1],(4,)*9,r,False)
        check(positive==states(OPEN[1],(4,)*9,r,True) and
              [-v for v in positive]==states(OPEN[0],(4,)*9,r,False),'opening')
        rate_keys[r] = positive[:2]
        for z in range(-32,33):
            check(len({step(z,e,r,False) for e in GAINS})==4,'current inverse')
        if r:
            for z in (13,26,-13,-26):
                check(len({step(z,e,r,c) for e,c in product(GAINS,(False,True))})==8,
                      'format and gain separation')
    check(len({v[1] for v in rate_keys.values()})==3,'rate separation')
    check(len({(32*a-26*b,32*a+26*b) for a,b in CAL})==6,'display separation')
    witness = [1,7,9,13,17,21,25,29]
    legal(witness)
    check([v>>2 for v in witness]==list(range(8)) and
          [i for i,v in enumerate(witness) if v&2]==[1],'word structure')
    # Every open state for a realized one-word current or change reading.
    outputs = [step(z,e,r,c) for z,e,r,c in product(range(-32,33),GAINS,(3,4),(False,True))]
    check(max(map(abs,outputs))<=32 and step(26,-4,3,True)<0,'signedness')
    return dict(exact_probabilities_only=dict(orders=OPEN+[witness],prices=bill(3),positive=rate_keys),
                distinct_programs=5*4**8,distinct_probability_functions=6*5*4**8,
                min_display_numerator_bound=40*32-34*32,denominator=3200,
                reversal=[step(0,4,3,False),step(26,-4,3,True)])


def goals():
    data = read('goals')
    count = Counter()
    for rec in data:
        g,k = rec['g'],rec['k']
        gains,r,flux,a,b = hidden(g,k)
        words = stream(g+200000).integers(36,size=(128,24)).tolist()
        for w in words:
            legal(w,24)
        out = [states(w,gains,r,flux) for w in words]
        check(canonical(dict(g=g,k=k,x=words,z=out,a=a,b=b,cost=rec['cost']))==canonical(rec),'goals')
        cost(rec['cost'])
        count.update(words=128,readings=3072,zero=sum(v==0 for w in out for v in w))
    return dict(count=count,seal=sha(data))
