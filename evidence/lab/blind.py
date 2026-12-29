"""Exact blind comparator for a declared mixture of direct and uniform
permutation bindings with a signed projection. No access to subsequent replies
in the policy. Each partition block contains buttons with identical codes
over all measured states. A hidden pair is resolved iff its blocks differ.
"""
from functools import lru_cache
from .baselines import association
from .worlds.bench import press,READ,HOME,STOP
from .schema import require,Decision
from .reader import Reader


@lru_cache(None)
def split(groups,state):
    return tuple(sorted(t for s in groups for t in (s&state,s&~state) if t))


@lru_cache(None)
def schedule(cap,fees=(5,30,20),direct=.5):
    """Canonical first two switches have perfect absolute association."""
    p,r,h=fees
    require(0<=cap<=16 and 0<=direct<=1 and min(fees)>=0)
    @lru_cache(None)
    def gain(groups):
        unresolved=sum(g.bit_count()*(g.bit_count()-1)//2 for g in groups)
        known=any(g&3==3 for g in groups)
        return 1-.5*((1-direct)*unresolved/15+direct*known)

    @lru_cache(None)
    def opt(groups,x,left):
        best=gain(groups),()
        if left<2 or len(groups)==6:
            return best
        for y in range(1,63):
            # Any sequence of presses followed by a reading is dominated
            # by the shortest equivalent sequence, with or without reset.
            new=split(groups,y)
            if len(new)==len(groups):
                continue
            for reset,diff in ((0,x^y),(1,y)):
                steps=diff.bit_count()+reset+1
                cost=(diff.bit_count()*p+reset*h+r)/1000
                if steps>left or 1-cost<=best[0]:
                    continue
                value,tail=opt(new,y,left-steps)
                if value-cost>best[0]+1e-12:
                    best=(value-cost,(7,)*reset+tuple(j for j in range(6) if diff>>j&1)+(6,)+tail)
        return best
    result=opt((63,),0,cap)
    size=opt.cache_info().misses
    opt.cache_clear()
    return *result,size


class OptimalBlind(Reader):
    bytes=0

    def __init__(self,direct=.5):
        self.direct=direct

    def begin(self,v):
        super().begin(v)
        self.seq=[]
        self.t=0
        if not v.legal:
            return
        order=sorted(range(6),key=lambda i:-association(v)[i])
        _,seq,_=schedule(v.remaining,(v.prices[0],v.prices[6],v.prices[7]),self.direct)
        self.seq=[press(order[i]) if i<6 else READ if i==6 else HOME for i in seq]

    def choose(self,v):
        a=self.seq[self.t] if self.t<len(self.seq) else STOP
        self.t+=1
        return Decision(a,((.5,),)*len(v.legal)),[float(k==a) for k in v.legal]
