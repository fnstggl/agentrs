"""Counts from Boolean guard shapes and observable pending histories."""
from collections import Counter
from itertools import combinations,product
import json

FREE=(0,1,2,4,6)
BOUND=(3,5,7)
ALL=(1<<32)-1


def check(ok,message):
    if not ok:
        raise ValueError(message)


def context(q,p):
    return sum((p>>j&1)<<k for j,k in enumerate(FREE))+sum((q>>j&1)<<k for j,k in enumerate(BOUND))


def matchings(indices):
    if not indices:
        yield ()
    for j in range(1,len(indices)):
        for rest in matchings(indices[1:j]+indices[j+1:]):
            yield ((indices[0],indices[j]),)+rest


def terms():
    for active in combinations(range(8),6):
        for matching in matchings(active):
            for signs in product((0,1),repeat=6):
                values=dict(zip(active,signs))
                yield tuple((i,j,values[i],values[j]) for i,j in matching)


def shape(guard):
    types=Counter(int(u in BOUND)+int(v in BOUND) for u,v,_,_ in guard)
    return types[0],types[1],types[2]


def encode(guard,table):
    a,b,c=(table[pair] for pair in guard)
    return tuple(x|y|z for x,y,z in zip(a,b,c,strict=True))


def make_guards():
    table={}
    for i,j in combinations(range(8),2):
        for a,b in product((0,1),repeat=2):
            mask=(1<<i)+(1<<j)
            value=(a<<i)+(b<<j)
            table[i,j,a,b]=tuple(sum(1<<p for p in range(32) if context(q,p)&mask==value)
                                   for q in range(8))
    data={encode(g,table):g for g in terms()}
    check(len(data)==26880 and all(sum(z.bit_count() for z in w)==148 for w in data),
          'signed disjoint guard class')
    return data


def behavior(a,d,recheck):
    parts=[]
    for yes,retry in zip(a,d,strict=True):
        start=retry&~yes
        end=(retry&yes) if recheck else yes
        waiting=start if recheck else ALL^yes
        parts.append((start,end,waiting) if start and end else (0,0,0))
    return tuple(parts)


def strongest(hist,capacity):
    selected=0
    for mass,number in sorted(hist.items(),reverse=True):
        taken=min(capacity,number)
        selected+=taken*mass
        capacity-=taken
        if not capacity:
            break
    return selected


def summarize(hist):
    # One terminal bit after two common openings. Fixed coding.
    mass=sum(f*n for f,n in hist.items())
    size=sum(hist.values())
    return dict(classes=size,representations=mass,histogram=dict(sorted(hist.items())),
                binary_floor=2+(size-1).bit_length(),
                mass_upper=[strongest(hist,1<<(n-2)) for n in (16,32)])


def literals(guard):
    return sorted([i,a,j,b] for i,j,a,b in guard)


def one(a,guards):
    long=Counter()
    short=Counter()
    sets=[set(),set()]
    two={}
    gap=None
    same_long=same_pair=0
    for mode in (0,1):
        for d in guards:
            triple=behavior(a,d,mode)
            pair=tuple((u,v) for u,v,w in triple)
            if mode:
                latch=behavior(a,d,0)
                same_long+=int(triple==latch)
                same_pair+=int(pair==tuple((u,v) for u,v,w in latch))
            long[triple]+=1
            short[pair]+=1
            sets[mode].add(triple)
            if pair in two and gap is None:
                old,prior=two[pair]
                for q,((x,y,z),(_,_,w)) in enumerate(zip(old,triple,strict=True)):
                    if z!=w:
                        bit=lambda t: (t&-t).bit_length()-1
                        gap=dict(guard=literals(guards[a]),latch=literals(guards[prior]),recheck=literals(guards[d]),q=q,
                                 initial=bit(x),intermediate=bit(w^z),last=bit(y))
                        break
            else:
                two[pair]=triple,d
    return (Counter(long.values()),Counter(short.values()),dict(
            retry_only=len(short),arbitrary=len(long),same_long=same_long,same_pair=same_pair,
            latch=len(sets[0]),recheck=len(sets[1]),
            common=len(sets[0]&sets[1]),empty=long[((0,0,0),)*8]),gap)


def run():
    guards=make_guards()
    count=Counter(shape(g) for g in guards.values())
    hist=Counter()
    short=Counter()
    rows=[]
    witness=None
    for key,n in sorted(count.items()):
        a=next(mask for mask,guard in guards.items() if shape(guard)==key)
        full,pair,summary,example=one(a,guards)
        witness=witness or example
        for stats,total in ((full,hist),(pair,short)):
            for mass,reps in stats.items():
                total[mass]+=n*reps
        rows.append(dict(shape=key,size=n,**summary))
    twins={name:sum(x['size']*x[name] for x in rows) for name in ('same_long','same_pair')}
    return dict(guards=len(guards),shapes=rows,twins=twins,full=summarize(hist),
                one_retry=summarize(short),gap=witness)


if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':'),sort_keys=True))
