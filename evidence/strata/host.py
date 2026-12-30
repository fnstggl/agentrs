"""Scalar integrated inspection readings. Geometry is evaluator-side only."""
from random import Random

KINDS=('dose','recovery','keep','code')


def walk(rng):
    path=[rng.randrange(12)]
    for _ in range(15):
        path.append(min(11,max(0,path[-1]+rng.randrange(3)-1)))
    return path


def group(h):
    rng=Random(47218060+h)
    a,b=walk(rng),walk(rng)
    old=[[5]*16,[5]*16,0]
    return dict(dose=([a,b,0],0),recovery=([a,b,1],0),keep=(old,0),code=(old,1))


def read(spec,flip,word):
    left,right,merge=spec
    if len(word) not in (32,48):
        raise ValueError('duration')
    previous=False
    total=0
    for index in word:
        if type(index) is not int or not 0<=index<=192:
            raise ValueError('beam command')
        x,y=divmod(index,12)
        now=x<16 and (abs(left[x]-y)<2 or abs(right[x]-y)<2)
        if now and not (merge and previous):
            total+=1
        previous=now
    return 64-total if flip else total


def words(h,name,count,width=32):
    rng=Random(f'strip/{h}/{name}')
    return [[rng.randrange(192) for _ in range(width)] for _ in range(count)]


def public(h):
    prefix=[[192]*32]+[[a for j in row for a in (j,192)] for row in words(h,'start',7,16)]
    return prefix,words(h,'passive',8),words(h,'late',16)


def goals(h):
    rng=Random(f'strip/{h}/passes')
    runs=[[12*i+y for _ in range(3) for i,y in enumerate(walk(rng))] for _ in range(512)]
    return words(h,'fresh',512,48)+runs
