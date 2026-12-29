"""Identical eight-row starts with a new objective. Direct-action stratum only."""
from dataclasses import replace
from itertools import product
from .worlds.pairs import details
from .worlds.bench import direct


def change_goal(seed):
    w,pairs,orientation=details(seed,hidden=False)
    ws=tuple(replace(w,laws=tuple(direct(wire,b) for wire,b in zip(wires,orientation)))
             for wires in product(*pairs))
    changed=tuple(replace(v,goal=(v.goal+1)%3) for v in ws)
    neutral=tuple(replace(v,target=1-v.target) for v in ws)
    return ws,changed,neutral
