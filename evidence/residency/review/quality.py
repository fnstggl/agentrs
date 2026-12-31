"""Blind six-unit footprints after one policy separator on independent sessions."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
import math
from random import Random


def curve(total):
    return min(3,max(0,19-total))


def local_error(k):
    """Expected absolute error of six-unit footprints at rank k."""
    error=sum(abs(curve(sum(p))-curve(k*6)) for p in product(range(4,9),repeat=k))
    return Fraction(error,3*5**k)


@lru_cache(None)
def moves(suffix,active):
    # suffix is reverse chronological with ranks assigned on first appearance.
    # active also includes up to four recent distinct files beyond this suffix.
    n=len(suffix)
    uniform=60-7*n
    out=[]
    for x in range(active+1):
        w=uniform*(20-active if x==active else 1)+140*suffix.count(x)
        v=(x,)+suffix[:5]
        labels={}
        child=tuple(labels.setdefault(k,len(labels)) for k in v)
        recent=max(len(labels),min(active+int(x==active),4))
        out.append(((x+1 if x<active else 0),(child,recent),w))
    return tuple(out)


def rank_distribution(ticks=32):
    """Fresh-session probabilities of requests at LRU stack ranks 3 and 4."""
    states={((),0):1}
    tally=[0,0]
    for _ in range(ticks):
        next_states=Counter()
        tally=[v*1200 for v in tally]
        for (suffix,active),mass in states.items():
            for rank,child,w in moves(suffix,active):
                next_states[child]+=mass*w
                if rank in (3,4):
                    tally[rank-3]+=mass*w
        states=next_states
    if sum(states.values())!=1200**ticks:
        raise ArithmeticError('missing paths')
    return tuple(Fraction(v,ticks*1200**ticks) for v in tally)


def fresh_session(r):
    out=[]
    for i in range(32):
        x=r.randrange(20)
        lag=r.randint(1,6)
        if r.randrange(10)<7 and lag<=i:
            x=out[-lag]
        out.append(x)
    return out


def arrival(x,s,c):
    queue=[]
    free=c
    out=[]
    for f in x:
        out.append(int(f in queue))
        if not out[-1]:
            while free<s[f]:
                free+=s[queue.pop(0)]
            queue.append(f)
            free-=s[f]
    return out


def average_error(x,s):
    fixed=(6,)*20
    reference=[arrival(x,s,c) for c in (16,17,18)]
    # Equal sizes of six give the same result at 16 and 17.
    two=arrival(x,fixed,16)
    three=arrival(x,fixed,18)
    return sum(abs(sum(r)-2*a-b) for r,a,b in zip(zip(*reference),two,three))


def arrival_sample(n=32768,seed=444013970):
    r=Random(seed)
    total=0
    for _ in range(n):
        s=tuple(r.randint(4,8) for _ in range(20))
        total+=average_error(fresh_session(r),s)
    mean=1-total/(n*96)
    half=math.sqrt(math.log(40)/(2*n))
    return dict(seed=seed,independent_worlds=n,total_thirds_wrong=total,
                mean=mean,hoeffding_95=[mean-half,mean+half])


def main():
    a,b=rank_distribution()
    score=1-local_error(3)*a-local_error(4)*b
    return dict(recent=dict(rank_three=float(a),rank_four=float(b),
                            local_error=[str(local_error(k)) for k in (3,4)],
                            score_fraction=str(score),score=float(score)),
                arrival=arrival_sample())


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,separators=(',',':')))
