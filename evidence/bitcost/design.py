"""Public price probes on interleaved values."""
from random import Random
from .interface import opening


def starters():
    return opening()+[[15,0]*5,[7,14]]


def fixed(b):
    r = Random(147172)
    if b=='passive':
        return opening()+[[r.randrange(576) for _ in range(10)] for _ in range(30)]
    if b=='coverage':
        channels = sum([r.sample(range(36),36) for _ in range(8)],[])
        return starters()+[[16*i+r.randrange(16) for i in channels[j:j+10]]
                           for j in range(0,280,10)]
    raise ValueError('fixed')
