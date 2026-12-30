"""Synthetic streaming accounting, implemented without the learner.
A transaction adds a signed amount. Only the final total is visible after reset.
"""
from random import Random

KINDS=('renew','reverse','arrears','delay','keep','invert','collision')

def host(seed,kind):
    rng=Random(seed)
    rates=[(0,0,0)]+[tuple(rng.choice((-3,-2,-1,1,2,3)) for _ in range(3)) for _ in range(3)]
    def answer(w):
        buckets=[0,0,0]
        cost=balance=increment=last=0
        for event in w:
            a,b,c=rates[event]
            if kind in ('renew','reverse','delay'):
                buckets=buckets[1:]+[buckets[0]*(-1 if kind=='reverse' else 1)]
                for k,x in enumerate((a,b,c)):
                    buckets[k]+=x
                cost=buckets[0]+(a if kind=='delay' else 0)
            elif kind=='arrears':
                balance+=increment+a
                increment+=b
                cost=balance+c
            elif kind in ('keep','invert'):
                cost+=a*(1 if kind=='keep' else -1)
            elif kind=='collision':
                cost+=a+(int(event!=0 and last!=0)*b)
                last=event
            else:
                raise ValueError(kind)
        return cost
    return answer

def goals(seed):
    r=Random(seed+372110)
    return [tuple(r.randrange(4) for _ in range(n)) for n in (12,20,28) for _ in range(32)]
