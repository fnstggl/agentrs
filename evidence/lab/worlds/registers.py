"""Stateful event processing. Only the host sees device structure."""
from random import Random


def make(key,kind):
    r=Random(f'register-installation/{key}')
    slots=r.sample(range(16),16)
    if kind in ('keep','relabel'):
        return lambda w:[(x&1)^int(kind=='relabel') for x in w]
    n={'queue':2,'counter':3}[kind]
    # Independently latched events, with an optional shared rollback.
    output=[i%4 for i in range(2**n)]
    r.shuffle(output)
    def answer(w):
        flags=[0]*n
        trace=[]
        for x in w:
            if x in slots[:2*n]:
                idx=slots.index(x)
                flags[idx//2]=int(idx%2==0)
            if kind=='counter':
                if x==slots[-1]:
                    flags=[0]*n
                elif x==slots[-2]:
                    flags[1]=1-flags[1]
            trace.append(output[sum(a*2**i for i,a in enumerate(flags))])
        return trace
    return answer
