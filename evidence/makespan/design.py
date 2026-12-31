"""Fixed public interventions."""
from random import Random
from .interface import opening


def starters():
    return opening()+[[7]*10]


def fixed(policy):
    rng = Random(603172)
    if policy=='passive':
        return opening()+[[rng.randrange(192) for _ in range(10)] for _ in range(30)]
    if policy=='coverage':
        jobs = sum([rng.sample(range(24),24) for _ in range(13)],[])
        return starters()+[[i*8+rng.randrange(8) for i in jobs[j:j+10]] for j in range(0,290,10)]
    raise ValueError('policy')
