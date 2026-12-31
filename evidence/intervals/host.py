"""Local interval meter. The acquisition port exposes signed differences only."""
from random import Random
from operator import add,sub
from capture.host import opening

KINDS = ('keep','invert','route','cascade','feedback')
ARITHMETIC = {'add':add,'sub':sub,'min':min,'max':max}


def require(ok):
    if not ok:
        raise ValueError('invalid interval input')


def term(rng):
    i,j,k = rng.sample(range(6),3)
    op = rng.choice(tuple(ARITHMETIC))
    other = rng.choice(tuple(ARITHMETIC))
    return i,j,k,op,other,rng.randrange(2)


def formula(stmt):
    i,j,k,o,p,right = stmt
    return [p,i,[o,j,k]] if right else [p,[o,i,j],k]


def sample(g):
    require(type(g) is int and g>=0)
    rng = Random(14096350+g)
    tasks = tuple(term(rng) for _ in range(4))
    sign = 1-2*rng.randrange(2)
    return tasks,sign,rng.randrange(1,6)


def device(g,k):
    require(k in KINDS)
    code,sign,route = sample(g)
    if k in KINDS[:3]:
        return (route,sign) if k=='route' else (0,-1 if k=='invert' else 1)
    return code,sign


def reference(g,k):
    code,s = device(g,k)
    if type(code) is int:
        return code,s
    wires = [-1,2] if k=='cascade' else [1,0]
    return [*map(formula,code),*wires],s


def value(stmt,row):
    i,j,k,first,second,right = stmt
    f,h = ARITHMETIC[first],ARITHMETIC[second]
    a,b,c = row[i],row[j],row[k]
    return h(a,f(b,c)) if right else h(f(a,b),c)


def lot(code,s,k,x):
    require(type(x) is list and 1<=len(x)<=13)
    require(all(type(a) is list and len(a)==6 and
            all(type(w) is int and -3<=w<=3 for w in a) for a in x))
    if type(code) is int:
        return [s*row[code] for row in x]
    # Store interval members, independent of the compiled update formula.
    segments = [[],[]]
    out = []
    for row in x:
        g,p,h,q = (value(t,row) for t in code)
        if k=='cascade':
            if g>0:
                segments[0].clear()
            segments[0].append(p)
            if h>sum(segments[0]):
                segments[1].clear()
            segments[1].append(q)
        else:
            split = (g>sum(segments[1]),h>sum(segments[0]))
            for i,v in enumerate((p,q)):
                if split[i]:
                    segments[i].clear()
                segments[i].append(v)
        out.append(s*(sum(segments[0])-sum(segments[1])))
    return out


def port(g,k):
    code,s = device(g,k)
    paid = 0

    def ask(x):
        nonlocal paid
        require(type(x) is list and len(x)==8 and paid<32)
        require(paid>=2 or x==opening(paid))
        y = lot(code,s,k,x)
        paid += 1
        return y

    return ask


def labels(g,k,tape):
    code,s = device(g,k)
    return [lot(code,s,k,x) for x in tape]


def goals(g):
    rng = Random(14196350+g)
    return [[[rng.randrange(-3,4) for _ in range(6)] for _ in range(13)] for _ in range(128)]
