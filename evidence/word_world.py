"""A mechanical simulation with no state or factor observations.
All worlds return the initial symbol and one symbol after each command.
"""
from random import Random
from word_software import software


def rail(seed,kind="single",recolor=None):
    r=Random(seed)
    def component():
        n=r.randrange(3,6)
        wrap=r.choice([False,True])
        drive=r.sample([-1,0,0,1],4)
        def step(s,a):
            v=s+drive[a]
            return v%n if wrap else max(0,min(n-1,v))
        return n,drive,step
    n,u,f=component()
    if kind=="single":
        m,v,g=1,[0]*4,lambda s,a:0
    else:
        m,v,g=component()
        # Exactly one command actuates both tracks. Avoid nominal products
        # which collapse to a single track or orthogonal independent axes.
        while sum(bool(a*b) for a,b in zip(u,v))!=1:
            m,v,g=component()
        if kind=="coupled":
            # Motion of the second axis now depends on the first.
            old=g
            def g(t,a,s):
                return old(t,a) if s!=n-1 else t
        elif kind!="pair":
            raise ValueError(kind)
    if recolor is not None:r=Random(recolor)
    lamps=[[r.randrange(4) for j in range(m)] for i in range(n)]
    def run(word):
        s=t=0
        obs=[lamps[0][0]]
        for a in word:
            assert a in range(4)
            t=g(t,a,s) if kind=="coupled" else g(t,a)
            s=f(s,a)
            obs.append(lamps[s][t])
        return tuple(obs)
    return run


def make(kind,seed):
    return software(seed) if kind=="queue" else rail(seed,kind)
