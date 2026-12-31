"""Scalar model of two simultaneous sample and hold channels, on the host only."""
from random import Random

KINDS = ('keep','invert','route','guard','copy')
OPS = ('add','sub','min','max')


def _require(ok):
    if not ok:
        raise ValueError('invalid capture request')


def _channel(rng):
    a,b,c = rng.sample(range(6),3)
    first,second = rng.choice(OPS),rng.choice(OPS)
    direction = rng.randrange(2)
    d,e = rng.sample(range(6),2)
    return (a,b,c,first,second,direction,d,e,rng.choice(OPS))


def draw(g):
    _require(type(g) is int and g>=0)
    rng = Random(12274310+g)
    meters = (_channel(rng),_channel(rng))
    polarity = 1-2*rng.randrange(2)
    route = rng.randrange(1,6)
    return {'keep':(0,1,None),'invert':(0,-1,None),'route':(route,polarity,None),
            'guard':(None,polarity,meters),'copy':(None,polarity,meters)}


def goals(g):
    rng = Random(12374310+g)
    return [[[rng.randrange(-3,4) for _ in range(6)] for _ in range(13)] for _ in range(128)]


def opening(j):
    _require(type(j) is int and j in (0,1))
    return [[0]*6 for _ in range(7)]+[[3*j]*6]


def _combine(name,x,y):
    if name=='add':
        return x+y
    if name=='sub':
        return x-y
    if name=='min':
        return min(x,y)
    if name=='max':
        return max(x,y)
    raise ValueError('invalid signal')


def _read(ch,row):
    a,b,c,first,second,side,d,e,p = ch
    if side:
        trigger = _combine(second,row[a],_combine(first,row[b],row[c]))
    else:
        trigger = _combine(second,_combine(first,row[a],row[b]),row[c])
    return trigger,_combine(p,row[d],row[e])


def _answer(spec,kind,lot):
    _require(type(lot) is list and 1<=len(lot)<=13)
    _require(all(type(row) is list and len(row)==6 and
                 all(type(z) is int and -3<=z<=3 for z in row) for row in lot))
    column,polarity,meters = spec
    if column is not None:
        return [polarity*row[column] for row in lot]
    out = []
    left = right = 0
    for row in lot:
        (a,x),(b,y) = (_read(ch,row) for ch in meters)
        if kind=='guard':
            left,right = x if a>right else left, y if b>left else right
        else:
            _require(kind=='copy')
            left,right = x if a>0 else right, y if b>0 else left
        out.append(polarity*max(left,right))
    return out


def labels(g,kind,lots):
    spec = draw(g)[kind]
    return [_answer(spec,kind,lot) for lot in lots]


def port(g,kind):
    spec = draw(g)[kind]
    count = 0

    def ask(lot):
        nonlocal count
        _require(type(lot) is list and len(lot)==8 and count<32)
        _require(count>=2 or lot==opening(count))
        reply = _answer(spec,kind,lot)
        count += 1
        return reply

    return ask


def witness(g,kind):
    """One reachable implementation for checking only."""
    column,polarity,meters = draw(g)[kind]
    if column is not None:
        return column,polarity
    rules = []
    for j,ch in enumerate(meters):
        a,b,c,o,p,s,d,e,w = ch
        expr = [p,a,[o,b,c]] if s else [p,[o,a,b],c]
        threshold,miss = (1-j,j) if kind=='guard' else (-1,1-j)
        rules.append([expr,threshold,[w,d,e],miss])
    return rules,polarity
