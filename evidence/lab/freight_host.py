"""Synthetic directed networks. A query opens a subset of eight anonymous
links. The response indicates reachability from dispatch to destination.
The learning process never receives the graph or the edit type.
"""
from random import Random
import numpy as np

def route(edges,code):
    reached={0}
    while True:
        n=len(reached)
        for k,(a,b) in enumerate(edges):
            if code>>k&1 and a in reached:
                reached.add(b)
        if n==len(reached):return int(5 in reached)

def world(seed):
    rng=Random(seed)
    path=[(0,1),(1,2),(2,5),(0,3),(3,4),(4,5)]
    order=list(range(8))
    rng.shuffle(order)
    spares=[(6,7),(8,9)]
    rest=path+spares
    start=1+rng.randrange(2)
    end=3+rng.randrange(2)
    single=path+[(start,end),spares[1]]
    two=path+[(start,end),(end,start)]
    # The next pair of bridges creates two short alternate paths. The directions
    # use different endpoints. Every rail remains operational by itself.
    weave=path+[(1,4),(3,2)]
    # A chain using two previously dormant edges to bypass the middle.
    chain=path+[(start,6),(6,end)]
    # Distribution change outside the additive model. Move an original link.
    moved=path.copy()+spares
    moved[1]=(1,4)
    cases={}
    for name,graph in zip(('keep','invert','bridge','return','weave','chain','move'),
                          (rest,rest,single,two,weave,chain,moved)):
        public=[graph[i] for i in order]
        cases[name]=np.array([route(public,c)^(name=='invert') for c in range(256)],dtype=np.int8)
    # Shared probes do not depend on the hidden permutation.
    first=[0,255]+rng.sample([1<<i for i in range(8)],6)
    return cases,first,order,start,end
