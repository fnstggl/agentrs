"""Privileged reset model for a simulated stepped test bed."""
from random import Random

KINDS = ('Keep','Flip','Local','Direct','Transit')
SIGMA = 1.25


def source(key,kind):
    if kind not in KINDS:
        raise ValueError('law')
    r = Random(key)
    ix = list(range(8))
    r.shuffle(ix)
    pairs = [ix[i:i+2] for i in range(0,8,2)]
    cap = [r.randint(2,6) for _ in ix]
    g = r.uniform(.85,1.15)
    s = r.choice((-1,1))
    return kind,cap,pairs,g*{'Keep':1,'Flip':-1}.get(kind,s)


def detail(spec,w):
    kind,c,pairs,slope = spec
    if type(w) is not list or not 1<=len(w)<=14 or any(type(t) is not int or not 0<=t<144 for t in w):
        raise ValueError('bad input')
    water = [0]*8
    pipe = [0]*8
    total = 0
    trace = []
    direct = dict(pairs) if kind in ('Direct','Transit') else {}
    for t in w:
        i,u = divmod(t,18)
        v,d = divmod(u,2)
        water = [max(a-d,0)+b for a,b in zip(water,pipe)]
        pipe = [0]*8
        if kind in ('Keep','Flip'):
            total += v
        else:
            water[i] += v
            for a,b in direct.items():
                spill = max(0,water[a]-c[a])
                water[a] -= spill
                if kind=='Direct':
                    water[b] += spill
                else:
                    pipe[b] = spill
            for j in range(8):
                if j not in direct:
                    limit = 4 if kind=='Local' else c[j]
                    run = max(0,water[j]-limit)
                    water[j] -= run
                    total += run
        trace.append(total)
    return trace,slope*total


def port(spec,key):
    rng = Random(120000+key)
    left = 32
    def measure(w):
        nonlocal left
        if not left or len(w)>6:
            raise ValueError('budget')
        mean = detail(spec,w)[1]
        left -= 1
        return mean+rng.gauss(0,1.25)
    return measure


def goals(key):
    r = Random(320000+key)
    lines = []
    for j in range(128):
        x = []
        for _ in range(r.randint(9,14)):
            i = x[-1]//18 if j>=64 and x and r.random()<.5 else r.randrange(8)
            x.append(18*i+2*r.randrange(9)+r.randrange(2))
        lines.append(x)
    return lines


def charges(x):
    n = sum(map(len,x))
    return dict(resets=len(x),replies=len(x),tokens=n,settings=3*n)
