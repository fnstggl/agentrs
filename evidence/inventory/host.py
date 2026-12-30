"""Bench and deployment environment. No model or evaluator functions on the public port."""
from random import Random


def world(seed,kind,recipient=False,width=3):
    if kind in ('keep','flip'):
        return [(i,) for i in range(5)],False,int(kind=='flip')^int(recipient)
    rng=Random(56000+seed*3+recipient)
    shared=rng.randrange(8)
    possible=[j for j in range(8) if j!=shared]
    tools=[tuple(sorted([shared]+rng.sample(possible,width-1))) for _ in range(5)]
    return tools,kind=='spend',int(recipient)


def related(seed,kind):
    tools,use,_=world(seed,kind)
    rng=Random(972000+seed)
    names=rng.sample(range(8),8)
    return [tuple(sorted(names[i] for i in row)) for row in rng.sample(tools,5)],use,1


def stock(m):
    return {j for j in range(8) if m>>j&1}


def outcomes(law,word):
    need,spend,flip=law
    available=set()
    observations=[]
    for code in word:
        if not 0<=code<517:
            raise ValueError(code)
        if 256<=code<261:
            required=set(need[code-256])
            ok=required.issubset(available)
            if ok and spend:
                available.difference_update(required)
            observations.append(int(ok)^flip)
        else:
            available.update(stock(code if code<256 else code-261))
    return observations


def trial(i,m,full):
    if not 0<=i<5 or not 0<=m<256 or full not in (0,1):
        raise ValueError('invalid intervention')
    return [m,256+i,261+255*full,256+i]


def goals(seed,recipient=False):
    rng=Random(533000+seed*2+recipient)
    words=[]
    def equip(p):
        return sum((rng.random()<p)<<j for j in range(8))
    while len(words)<128:
        w=[equip(.72),256+rng.randrange(5)]
        for _ in range(3 if recipient else 2):
            w.extend([261+equip(.35),256+rng.randrange(5)])
        if w not in words:
            words.append(w)
    return words
