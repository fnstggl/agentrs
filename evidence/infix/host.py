"""Compatibility meter for anonymous scoring formulas. Recursive parse, final reply only."""
from random import Random

KINDS = ('keep','invert','route','priority','pending')


def require(ok):
    if not ok:
        raise ValueError('invalid expression request')


def word(initial,*pairs):
    require(type(initial) is int and 0<=initial<7)
    out = [initial]
    for key,value in pairs:
        require(type(key) is type(value) is int and 0<=key<21 and 0<=value<7)
        out.append((key+1)*7+value)
    return out


OPENINGS = ([1],word(1,(0,5)))


def draw(rng,length):
    return word(rng.randrange(7),*((rng.randrange(21),rng.randrange(7)) for _ in range(length)))


def readings(g):
    require(type(g) is int and g>=0)
    r = Random(15796350+g)
    return r.sample(range(21),21),bool(r.randrange(2))


def reference(g,k):
    require(k in KINDS)
    table,flag = readings(g)
    if k in KINDS[:2]:
        return ['immediate',list(range(21))],k=='invert'
    return ['immediate' if k=='route' else k,table],flag


def binary(op,a,b):
    return (min(a,b),max(a,b),min(a+b,6),max(0,a-b),
            abs(a-b),(a+b)//2,6-abs(a-b))[op]


def parse(style,mapping,formula):
    require(type(formula) is list and 1<=len(formula)<=13)
    require(type(formula[0]) is int and 0<=formula[0]<7)
    require(all(type(t) is int and 7<=t<154 for t in formula[1:]))
    ops = [(-1,-1)]+[divmod(mapping[t//7-1],7) for t in formula[1:]]
    def solve(a,b):
        if a==b:
            return formula[a]%7
        # Outermost split at the weakest level. Break ties by association.
        level = 0 if style=='immediate' else min(ops[j][0] for j in range(a+1,b+1))
        positions = [j for j in range(a+1,b+1) if style=='immediate' or ops[j][0]==level]
        j = positions[0] if style=='pending' and level==0 else positions[-1]
        return binary(ops[j][1],solve(a,j-1),solve(j,b))
    return solve(0,len(formula)-1)


def device(style,table,flag):
    require(style in ('immediate','priority','pending') and sorted(table)==list(range(21)))
    require(type(flag) is bool)
    table = tuple(table)
    paid = 0
    def ask(x):
        nonlocal paid
        require(type(x) is list and len(x)<=6 and paid<32 and (paid>=2 or x==OPENINGS[paid]))
        y = parse(style,table,x)
        paid += 1
        return 6-y if flag else y
    return ask


def port(g,k):
    model,flag = reference(g,k)
    return device(*model,flag)


def answers(g,k,x):
    model,flag = reference(g,k)
    z = [parse(*model,w) for w in x]
    return [6-y for y in z] if flag else z


def goals(g):
    rng = Random(15896350+g)
    return [draw(rng,n) for n in (6,7,9,12) for _ in range(32)]
