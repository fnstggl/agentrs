"""Independent reconstruction of public 16-channel histories and reference prices."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
import gzip
import hashlib
import json
import math
import sys

GROUPS=range(360500,360508)
CASES=('Plain','Reverse','Rewire','Adjacent','Posted')
BUYERS=('blind','cover','mixed','rival')
KEYS=list(product(GROUPS,CASES))
OPEN=[[0]*8,[65535,0]*4]
PAIRS=[(1<<a)|(1<<b) for a in range(16) for b in range(a+1,16)]
RATES=(2,5,10)
HEADS=tuple((100-f,m) if flipped else (f,100-m)
           for flipped,f,m in product((False,True),RATES,RATES))


def require(ok,what):
    if not ok:
        raise ValueError(what)


def canonical(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else canonical(x)).hexdigest()


def read(folder,stage):
    raw=gzip.decompress((Path(folder)/(stage+'.json.gz')).read_bytes())
    rows=json.loads(raw)
    require(canonical(rows)==raw,'canonical archive')
    require([(item['g'],item['k']) for item in rows]==KEYS,'panel membership')
    return {key:r for key,r in zip(KEYS,rows,strict=True)}


def timing(costs):
    costs=list(costs)
    for c in costs:
        require(all(type(c[k]) in (float,int) and math.isfinite(c[k]) and c[k]>=0
                for k in ('cpu','wall')) and type(c['kib']) is int and c['kib']>0,'meter')
    return dict(cpu=math.fsum(v['cpu'] for v in costs),wall=math.fsum(v['wall'] for v in costs),
                peak_cpu=max(v['cpu'] for v in costs),peak_kib=max(v['kib'] for v in costs))


def eligible(record,cap):
    return record['cpu']<=cap and record['kib']<=512*1024


def valid(words,n):
    require(type(words) is list and all(type(w) is list and len(w)==n and
            all(type(t) is int and 0<=t<65536 for t in w) for w in words),'trace format')


def tariff(words):
    valid(words,8)
    n=len(words)
    require(0<=n<=32 and words[:2]==OPEN[:n],'openers and quota')
    return dict(actions=26*n,fields=128*n,tokens=16*n,clocks=8*n,resets=n,requests=n,replies=8*n)


@lru_cache(2048)
def neighbors(edges):
    require(tuple(sorted(set(edges)))==edges and len(edges)>0,'ordered pairs')
    graph=[0]*16
    for p in edges:
        require(type(p) is int and p in PAIRS,'two-endpoint edge')
        lo=p&-p
        graph[lo.bit_length()-1]|=p^lo
    return tuple(graph)


def hit(delta,g):
    while delta:
        bit=delta&-delta
        delta-=bit
        if g[bit.bit_length()-1]&delta:
            return 1
    return 0


def clean(words,edges,posted):
    require(type(posted) is bool,'write rule')
    g=neighbors(tuple(edges))
    all_bits=[]
    for w in words:
        ref=0
        bits=[]
        for t in w:
            fires=hit(ref^t,g)
            bits.append(fires)
            if fires or not posted:
                ref=t
        all_bits.append(bits)
    return all_bits


def flatten(rows):
    return [v for row in rows for v in row]


@dataclass(frozen=True)
class Logger:
    edges: tuple
    posted: bool
    off: int
    on: int

    def clean(self,x):
        return clean(x,self.edges,self.posted)

    def prices(self,x):
        return [[self.on if t else self.off for t in row] for row in self.clean(x)]


@lru_cache(None)
def instance(group,case):
    require(case in CASES,'law')
    r=Random(group)
    indices=set()
    # 16 of 120 uses distinct rejection sampling. The public mask list
    # is ordered by endpoint IDs, while stored models use numeric order.
    while len(indices)<16:
        indices.add(r.randrange(120))
    drawn=tuple(sorted(PAIRS[i] for i in indices))
    switch=PAIRS[1+r.randrange(119)]
    off=RATES[r.randrange(3)]
    on=100-RATES[r.randrange(3)]
    flip=r.getrandbits(1)
    if case in CASES[:2]:
        flip=case=='Reverse'
    if flip:
        off,on=100-off,100-on
    edges=(3,) if case in CASES[:2] else ((switch,) if case=='Rewire' else drawn)
    return Logger(edges,case=='Posted',off,on)


def uniforms(g):
    r=Random(g+100000)
    return [[r.random() for _ in range(8)] for _ in range(32)]


def below(u,v):
    a,b=u.as_integer_ratio()
    return int(100*a<v*b)


def noisy(g,k,words):
    price=instance(g,k).prices(words)
    return [[below(u,v) for u,v in zip(row,rates,strict=True)] for row,rates in
            zip(uniforms(g)[:len(words)],price,strict=True)]


def mask(r):
    pool=list(range(16))
    z=0
    for _ in range(2+r.randrange(4)):
        j=r.randrange(len(pool))
        z|=1<<pool[j]
        pool[j]=pool[-1]
        pool.pop()
    return z


def goals(group):
    r=Random(group+200000)
    out=[]
    for i in range(128):
        w=[]
        value=0
        for _ in range(24):
            selected=mask(r)
            value=(value^selected) if i<64 else selected
            w.append(value)
        out.append(w)
    return out


def bins(z,y):
    require(len(z)==len(y) and all(type(v) is int and v in (0,1)
        for vec in (z,y) for v in vec),'binary head')
    c=[0]*4
    for u,v in zip(z,y):
        c[u*2+v]+=1
    return tuple(c)


@lru_cache(4096)
def integrate(c):
    odds=[]
    for u,v in HEADS:
        factor=(100-u,u,100-v,v)
        mass=1
        for k,b in zip(c,factor):
            mass*=b**k
        odds.append(mass)
    return tuple(Fraction(sum(w*k for w,k in zip(odds,q)),100*sum(odds)) for q in zip(*HEADS))


def head(z,y):
    return integrate(bins(z,y))


def losses(coeff,z,p):
    require(len(z)==len(p)==3072 and all(type(h) is int and h in (0,1) for h in z)
            and all(type(v) is int and 0<=v<=100 for v in p),'grade inputs')
    mid=1536
    def mse(cnt,flip=False):
        err=0
        for (status,t),n in cnt.items():
            prob=coeff[status]
            if flip:
                prob=1-prob
            err+=n*(prob-Fraction(t,100))**2
        return err/sum(cnt.values())
    early=Counter(zip(z[:mid],p[:mid]))
    late=Counter(zip(z[mid:],p[mid:]))
    walk=1-mse(early)
    sparse=1-mse(late)
    return dict(q=(walk+sparse)/2,walk=walk,sparse=sparse,inverse=1-mse(early+late,True))


def score_worst(truth):
    return 1-Fraction(sum((100-2*u)**2 for u in truth),len(truth)*10000)
