"""Instrument behind a paid port. No imports from the synthesis code."""
from random import Random
from itertools import product

KINDS=('snap','slide','keep','reverse')
PILOT=range(4)
GROUPS=range(20,28)


def system(group,kind):
    rng=Random(329145+group)
    if kind in ('keep','reverse'):
        return [],int(kind=='reverse')
    if kind=='snap':
        population=list(product(range(6,19),range(1,7),range(1,7)))
    else:
        population=[(0,a,b) for a,b in product(range(1,11),repeat=2)]
    return [(c,a,b,rng.randint(1,8)) for c,a,b in rng.sample(population,8)],0


def reading(device,word):
    parts,flip=device
    if not parts:
        v=round(1000*word[-1][0]/24)
    else:
        top=0
        response=0
        for center,a,b,gain in parts:
            value=0
            for x,p in word:
                if center:
                    if x>=center+a*p:
                        value=1
                    elif x<=center-b*p:
                        value=0
                elif x>value+p*a:
                    value=x-p*a
                elif x<value-p*b:
                    value=x+p*b
            response+=value*gain
            top+=(1 if center else 24-a)*gain
        v=round(1000*response/top)
    return 1000-v if flip else v


def goals(group):
    rng=Random(841302+group)
    return [[[rng.randrange(25),rng.randint(1,3)] for _ in range(length)]
                 for length in (10,14) for _ in range(64)]


def anchors():
    return [[[0,1]]*6,[[0,1]]*5+[[24,1]]]


def menu(tape):
    rng=Random(514002+tape)
    result=[]
    for _ in range(30):
        items=[]
        for i in range(48):
            u,v,w=[rng.randrange(25) for _ in range(3)]
            p,q,r=[rng.randint(1,3) for _ in range(3)]
            if i%4==0:
                word=[[0,1]]*5+[[u,p]]
            elif i%4==1:
                word=[[0,1]]*4+[[max(u,v),p],[min(u,v),q]]
            elif i%4==2:
                word=[[0,1]]*3+[[u,p],[v,q],[w,r]]
            else:
                word=[[rng.randrange(25),rng.randint(1,3)] for _ in range(6)]
            items.append(word)
        result.append(items)
    return result
