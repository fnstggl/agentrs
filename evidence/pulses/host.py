"""Unlabelled observations and held traces. Keep separate from investigation."""
from random import Random
from .interface import validate,opening

LAWS = ('Plain','Invert','Rotate','Follow','Bridge')


def site(g,k):
    if k not in LAWS:
        raise ValueError('instrument')
    gen = Random(g)
    channels = [gen.randint(8,32)*(1-2*gen.getrandbits(1)) for _ in range(16)]
    rotation = gen.randint(1,15)
    offset,scale = gen.uniform(30,50),gen.uniform(.9,1.1)
    sign = 1-2*gen.getrandbits(1)
    if k in LAWS[:3]:
        shift = rotation if k=='Rotate' else 0
        channels = [8 if (j+shift)%16<8 else 24 for j in range(16)]
    return dict(law=k,channels=channels,offset=offset,scale=scale,
                sign={'Plain':1,'Invert':-1}.get(k,sign))


def energy(s,line):
    validate(line,16)
    samples = [(t//32,s['channels'][t%16]*(-1 if t&16 else 1)) for t in line]
    if s['law'] in LAWS[:3]:
        return sum(x*x for _,x in samples)
    def previous(j,b):
        return next((x for a,x in reversed(samples[:j])
                     if (a==b)==(s['law']=='Follow')),0)
    return sum((x-previous(j,a))**2 for j,(a,x) in enumerate(samples))


def clean(s,line):
    return s['sign']*(s['offset']+s['scale']*(energy(s,line)/1024))


def sensor(g,k):
    s = site(g,k)
    noise = Random(g+200000)
    n = 0
    def ask(line):
        nonlocal n
        validate(line)
        if n>=32 or n<2 and line!=opening()[n]:
            raise ValueError('call')
        n+=1
        return clean(s,line)+noise.gauss(0,.14)
    return ask


def goals(g):
    r = Random(g+900000)
    return [[r.randrange(64) for _ in range(r.randint(12,16))] for _ in range(128)]
