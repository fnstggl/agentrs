"""A new billing rule, supplied as a black box to the investigator."""
from .propagation_host import host
from random import Random
KINDS=('single','shared','signed','collision','keep','invert','renew','reverse','arrears','delay','mixed')

def make(seed,k):
    if k not in ('single','shared','signed','mixed'):
        return host(seed,k)
    r=Random(seed+64133)
    price=[0]+r.sample([-3,-2,-1,1,2,3],3)
    m={'single':[0,0,1],'shared':[0,1,1],'signed':[-2,0,1],'mixed':[-2,0,1]}[k]
    r.shuffle(m)
    base=host(seed,'reverse' if k=='mixed' else 'keep')
    table=[[x*y for y in price] for x in [0]+m]
    def bill(w):
        return base(w)+sum(table[a][b] for a,b in zip(w,w[1:]))
    return bill
