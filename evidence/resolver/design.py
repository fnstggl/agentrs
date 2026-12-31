"""Schedules independent of installation, past replies and hidden routing."""
from random import Random


def fixed(policy):
    r = Random(325834)
    if policy=='passive':
        return [[]]+[[r.randrange(20) for _ in range(8)] for _ in range(31)]
    if policy=='coverage':
        return ([[]]+[[2*j+1] for j in r.sample(range(10),10)]+
                [[2*j,2*j+1] for j in r.sample(range(10),10)]+
                [[2*j+r.randrange(2) for j in r.sample(range(10),8)] for _ in range(11)])
    raise ValueError('schedule')
