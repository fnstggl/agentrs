"""Synthetic A/B staffing decision service. Never imported by a buyer."""
from random import Random
from itertools import combinations

KINDS=('same','handoff','keep','recode')


def draw(h):
    rng=Random(917502+h)
    pairs=rng.sample(list(combinations(range(8),2)),6)
    base=[[i,j,0,rng.choice([-1,1])] for i,j in pairs]
    mixed=[e.copy() for e in base]
    for k in sorted(rng.sample(range(6),3)):
        mixed[k][2]=1
        if rng.getrandbits(1):
            mixed[k][:2]=reversed(mixed[k][:2])
    return dict(same=(base,0),handoff=(mixed,0),keep=([],0),recode=([],1))


def value(g,plan):
    prev=set()
    score=0
    for m in plan:
        if type(m) is not int or not 0<=m<256:
            raise ValueError("invalid team mask")
        now={k for k in range(8) if m & 1<<k}
        score+=len(now)
        for x,y,d,s in g:
            if y in now and x in (prev if d else now):
                score+=s
        prev=now
    return score


def answer(g,flip,a,b):
    if len(a)!=len(b) or len(a) not in (5,10):
        raise ValueError("duration")
    return int(value(g,a)>=value(g,b))^flip


def stream(h,key,n,length=5,balanced=False):
    rng=Random(f'AB/schedules/{h}/{key}')
    entries=[]
    for i in range(n):
        a=[rng.randrange(256) for _ in range(length)]
        if balanced:
            bits=[(u>>j)&1 for u in a for j in range(8)]
            rng.shuffle(bits)
            b=[sum(v<<k for k,v in enumerate(bits[j:j+8])) for j in range(0,len(bits),8)]
        else:
            b=[rng.randrange(256) for _ in range(length)]
        entries.append([a,b])
    return entries


def public(h):
    tie=stream(h,'start',1)[0][0]
    opening=[[tie,tie]]+stream(h,'shared',7,balanced=True)
    fixed=[]
    for j in range(8):
        # A balanced cyclic assignment against the same crews reordered.
        left=[sum(1<<((j+2*t+i)%8) for i in range(3)) for t in range(5)]
        right=[left[k] for k in (1,3,0,4,2)]
        fixed.append([left,right])
    options=[stream(h,f'options/{i}',32)+stream(h,f'balanced/{i}',32,balanced=True) for i in range(8)]
    late=stream(h,'rebuild',16)
    return opening,fixed,options,late
