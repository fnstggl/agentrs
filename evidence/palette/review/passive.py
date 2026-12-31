"""Exact blind-design ceilings. This reads no realized pilot schedules or outcomes."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import json
if __package__:
    from . import capacity as c
else:
    import capacity as c


def order_distribution(capture):
    # Memory state consists of depth, root still recoverable, and count.
    # Keep integer weights throughout, with common denominator 100^8.
    state={(0,True,0):1}
    for _ in range(8):
        fresh=Counter()
        for (depth,alive,count),v in state.items():
            for action,price in enumerate((32,24,22,22)):
                d=depth
                kept=alive
                if action==0 and not depth:
                    kept=False
                if action==1:
                    d=min(5,depth+1)
                if action==2:
                    d=max(0,depth-1)
                informative=action<2 if capture else d>0 or not kept
                fresh[d,kept,count+int(informative)]+=price*v
        state=fresh
    result=Counter()
    for (_,_,i),v in state.items():
        result[i]+=v
    c.check(sum(result.values())==100**8,'order mass')
    return result


@lru_cache(maxsize=None)
def budget(bits):
    n,h,w=c.constants()
    return c.limits(n,h,w,1<<bits)


def average(capture,total):
    dist=order_distribution(capture)
    states={8:1}
    for _ in range(total-2):
        next_counts=Counter()
        for j,n in states.items():
            for k,m in dist.items():
                next_counts[j+k]+=m*n
        states=next_counts
    mass=sum(states.values())
    results=Counter()
    for i,n in states.items():
        values=budget(i)
        for field,v in values.items():
            if field!='leaves':
                results[field]+=n/mass*v
    results['mean_bit_budget']=sum(k*v for k,v in states.items())/mass
    return dict(results)


def coverage():
    q=[0,63,199,248,9,18]
    remaining=[sum(len({c.reply(r,t) for t in q[:i]})==1 for r in c.local())
               for i in range(2,len(q)+1)]
    # One Capture bit already known forces all six. The first Reference
    # bit is known, and at most 31 five-bit continuations occur.
    choices=Counter()
    for r in c.local():
        choices[c.reply(r,0),tuple(c.reply(r,t) for t in q[1:])]+=1
    size=len(choices)//2
    n,h,w=c.constants()
    return dict(remaining=remaining,possible_reference_continuations=size,
                capture=c.limits(n,h,w,1<<114),reference=c.limits(n,h,w,size<<114))


def run():
    return dict(separating_prefix=coverage(),
            editing={law:{n:average(law=='Capture',n) for n in (16,32)}
                     for law in ('Capture','Reference')})


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
