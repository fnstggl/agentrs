"""Nonlinear compensating linkages. Fixed XOR-only effects cannot satisfy B04."""
from dataclasses import replace
from .pairs import twins,details


def actuators(seed,n=2,hidden=True):
    if n not in (2,3):
        raise ValueError(n)
    ws=twins(seed,hidden=hidden)
    w,groups,_=details(seed,hidden)
    def movement(x):
        result=0
        if n==2:
            for u,v in groups:
                active=(x & ((1<<u)|(1<<v))).bit_count()
                if active:
                    result|=1<<u
                if active==1:
                    result|=1<<v
        else:
            # Two independent blocks. A third latch cancels the second wire.
            # Unused pair supplies one actuator to each block.
            other=(w.goal+1)%3
            for (u,v),z in zip((groups[w.goal],groups[other]),groups[(w.goal+2)%3]):
                active=(x & ((1<<u)|(1<<v)|(1<<z))).bit_count()
                if active:
                    result|=1<<u
                if 0<active<3:
                    result|=1<<v
        return result
    mapping=tuple(map(movement,w.movement))
    return tuple(replace(a,movement=mapping) for a in ws)
