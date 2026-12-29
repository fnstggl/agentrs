"""Grading only. A small bit register with latent sequential transformations."""
from random import Random
from word_exact import _materialize
from word_agent import deploy_from_arrays


def flip_head():
    return (1,(1,1,1,1),(1,0))


def random_rule(seed):
    r=Random(seed)
    # Require the control state to be reachable and affect at least one token.
    while True:
        rows=tuple(r.randrange(2) for _ in range(4))
        if rows[:2]!=(0,0) and rows!=(1,1,1,1):break
    b=r.randrange(2)
    return r.choice((-1,1)),rows,(b,1-b)


def build(rule,seed,n):
    r=Random(seed)
    direction,delta,masks=rule
    spill,remove,end=(r.randrange(2) for i in range(3))
    buttons=r.sample(range(4),4)
    lights=r.sample(range(4),4)
    def advance(q,a):
        c=buttons[a]
        if c<2:
            if len(q)==n and not spill:return q
            return (q+(c,))[-n:]
        if c==2:return q[1:] if remove==0 else q[:-1]
        y=list(q)
        state=0
        for j in range(len(q)) if direction==1 else reversed(range(len(q))):
            if masks[state]:y[j]=1-y[j]
            state=delta[2*state+q[j]]
        return tuple(y)
    def show(q):
        return lights[2 if not q else 3 if len(q)==n else q[-end]]
    m=_materialize((),advance,show)
    return deploy_from_arrays(m["graph"],m["labels"]),m
