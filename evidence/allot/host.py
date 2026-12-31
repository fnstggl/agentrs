"""Only the two lists and the terminal display are on the public port."""
from random import Random
from functools import lru_cache

LAWS = ('Aligned','Reverse','Binding','Queue','Flexible')
OPEN = [[[],[]],[[0],[0]]]


def axis(j):
    return [int(i==j) for i in range(8)]


def site(g,k):
    if k not in LAWS:
        raise ValueError('family')
    r = Random(g)
    dense = [[r.randint(-64,64) for _ in range(8)] for _ in range(2)]
    simple = [axis(r.randint(1,7)) for _ in range(2)]
    offset,scale = r.uniform(6,10),r.uniform(2,3)
    orientation = 1-2*r.getrandbits(1)
    return dict(k=k,v=dense if k in LAWS[3:] else simple if k=='Binding' else [axis(0)]*2,
                sign={'Aligned':1,'Reverse':-1}.get(k,orientation),offset=offset,scale=scale)


def validate(item,limits=(8,12)):
    if (type(item) is not list or len(item)!=2 or
        any(type(a) is not list or len(a)>m or
            any(type(u) is not int or not 0<=u<256 for u in a)
            for a,m in zip(item,limits))):
        raise ValueError('list format')


def project(weights,code):
    return sum(w if code&(1<<i) else -w for i,w in enumerate(weights))


def matches(s,item):
    validate(item)
    a,b = [[project(v,t) for t in row] for v,row in zip(s['v'],item,strict=True)]
    if s['k'] in LAWS[:3]:
        return sum(d<=u for d,u in zip(a,b))

    @lru_cache(None)
    def best(i,j):
        if i==len(a) or j==len(b):
            return 0
        # If request i is used, its earliest compatible slot dominates every later one.
        stop = next((t for t in range(j,len(b)) if b[t]>=a[i]),None)
        keep = 0 if stop is None else 1+best(i+1,stop+1)
        return keep if s['k']=='Queue' else max(keep,best(i+1,j))

    return best(0,0)


def clean(s,item):
    return s['sign']*(s['offset']+s['scale']*matches(s,item))


def service(g,k):
    s = site(g,k)
    noise = Random(g+200000)
    n = 0
    def ask(item):
        nonlocal n
        validate(item,(6,6))
        if n>=32 or (n<2 and item!=OPEN[n]):
            raise ValueError('quota or opening')
        n += 1
        return clean(s,item)+noise.gauss(0,.18)
    return ask


def goals(g):
    r = Random(g+800000)
    cases = []
    for _ in range(128):
        lengths = r.randint(7,8),r.randint(7,12)
        cases.append([[r.randrange(256) for _ in range(n)] for n in lengths])
    return cases


def costs(x):
    requests,slots = (sum(len(row[j]) for row in x) for j in range(2))
    return dict(requests=requests,slots=slots,resets=len(x),readings=len(x),
                actions=requests+slots+len(x))
