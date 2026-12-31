"""Finite calculations on the motion prior, with no installation records."""
from collections import Counter
from functools import lru_cache
from itertools import product,combinations,combinations_with_replacement
from math import comb,log2,fsum
import json
import sys
import time
import numpy as np

HOME=2*np.arange(6)
ALL=np.array(list(product((-1,0,1),repeat=6)),dtype=int)
COUNT=729**7
RULES=('Direct','Yield','Dwell')


def check(x):
    if not x:
        raise ValueError('certificate failed')


def sensed(positions):
    return np.stack([((positions-p)%13<4).sum(axis=-1) for p in range(13)],axis=-1)


def move(state,commands,kind):
    old,paused=state
    q=(old+commands*(~paused))%13
    clash=(q[...,None,:]==q[...,None]).sum(axis=-1)>1
    hold=(~paused)&clash if kind=='Dwell' else np.zeros_like(clash)
    return (np.where(clash,old,q) if kind=='Yield' else q),hold


def initial(arr):
    return np.broadcast_to(HOME,arr.shape).copy(),np.zeros_like(arr,dtype=bool)


def run(arr,ticks,kind):
    s=initial(arr)
    for c in ticks:
        s=move(s,arr*c,kind)
    return s


def worst_depth(rows):
    # Outcomes are partitioned over distinct observable signatures.
    n=len(rows)
    tests=[]
    for col in np.unique(rows.T,axis=0):
        groups=[int.from_bytes(np.packbits(col==k,bitorder='little').tobytes(),'little')
                for k in np.unique(col)]
        tests.append(groups)
    width=max(map(len,tests))
    @lru_cache(None)
    def possible(ids,d):
        size=ids.bit_count()
        if size<=1:
            return True
        if size>width**d:
            return False
        options=[]
        for j,parts in enumerate(tests):
            freq=[(ids&q).bit_count() for q in parts]
            high=max(freq)
            if high==size or high>width**(d-1):
                continue
            if high==1:
                return True
            options.append((high,sum(n*n for n in freq),j))
        for _,_,j in sorted(options):
            children=sorted((ids&q for q in tests[j]),key=int.bit_count,reverse=True)
            if all(possible(child,d-1) for child in children):
                return True
        return False
    for depth in range(1,14):
        if possible((1<<n)-1,depth):
            return depth
    raise ValueError('depth')


def observations():
    signatures={}
    for kind in RULES:
        state=initial(ALL)
        observed=[]
        classes=[]
        for j in range(1,12):
            state=move(state,ALL,kind)
            observed.append(sensed(state[0]))
            u=np.unique(np.hstack(observed),axis=0)
            classes.append(len(u))
            if j==1:
                signatures[kind]=dict(isolated=len(u),isolated_depth=(
                    signatures['Direct']['isolated_depth'] if kind=='Dwell' else worst_depth(u)))
            if j==5 and kind=='Direct':
                signatures[kind]['repetition_depth']=worst_depth(u)
        signatures[kind]['repeat_classes']=classes
    return signatures


def entropy(p):
    return -fsum(float(v)*log2(float(v)) for v in p if v)


def information():
    records=[]
    special={}
    for length in range(1,6):
        for n in range(1,length+1):
            for q in combinations_with_replacement(range(1,length+1),n):
                if sum(q)!=length:continue
                effects=np.asarray(list(product((-1,0,1),repeat=n)))@q
                for sensor in range(13):
                    hit=[((i+effects-sensor)%13<4).mean() for i in HOME]
                    dist=np.array([1.])
                    for chance in hit:
                        dist=np.convolve(dist,[1-chance,chance])
                    h=entropy(dist)
                    records.append(h)
                    if h>2.205818:
                        check(n==1)
                        col=sensed((HOME+ALL*q[0])%13)[:,sensor]
                        check(abs(h-entropy(np.bincount(col)/729))<1.e-12)
                        special[q[0],sensor]=col
    peak=max(records)
    ordinary=max(h for h in records if h<=2.205818)
    joint=max(entropy(np.bincount(a*7+b)/729)
              for a,b in combinations(special.values(),2))
    low=min(entropy(np.bincount(a)/729) for a in special.values())
    check(joint-low<ordinary and peak<2.230066)
    cap=7*2.230066+23*2.205818
    check(cap<log2(COUNT))
    return dict(prior_bits=log2(COUNT),partition_sensor_pairs=len(records),
                max_marginal=peak,ordinary_max=ordinary,
                special=list(special),best_pair=joint,second_given_first=joint-low,
                fixed_thirty_upper=cap,adaptive_fourteen_upper=14*log2(7))


def merged():
    pos=move(initial(ALL),ALL,'Yield')[0]
    effective=sensed(pos)
    _,multiplicity=np.unique(effective,axis=0,return_counts=True)
    types=Counter(map(int,multiplicity))
    totals={1:1}
    for _ in range(7):
        next_row=Counter()
        for x,n in totals.items():
            for y,m in types.items():
                next_row[x*y]+=n*m
        totals=next_row
    def largest(k):
        acc=0
        for m in sorted(totals,reverse=True):
            qty=min(k,totals[m])
            acc+=qty*m
            k-=qty
        return acc/COUNT
    check(sum(f*m for f,m in totals.items())==COUNT)
    cells=(ALL[:,:-1]==1)&(ALL[:,1:]==-1)
    no=int((~cells.any(1)).sum())
    # Two-tick law detection given at least one immediate collision.
    a=sensed(run(ALL,[1,1],'Direct')[0])
    b=sensed(run(ALL,[1,1],'Dwell')[0])
    check(np.array_equal((a!=b).any(1),cells.any(1)))
    return dict(yield_effective_columns=len(multiplicity),multiplicities=types,
                yield_stationary_columns=int((effective==sensed(HOME)).all(1).sum()),
                immediate_collision_somewhere=1-(no/729)**7,
                exact_direct_16=7**14/COUNT,exact_yield_16=largest(7**14),
                isolated_only_32_direct=3**30/COUNT,isolated_only_32_yield=largest(3**30))


def alias(pair):
    def profiles(rule,column):
        v=np.asarray(column)
        return np.array([sensed(run(v,[1]*k,rule)[0]) for k in range(12)])
    a,b=[profiles(*u) for u in pair]
    h=(a!=b).sum(1)
    j=int(np.flatnonzero(h)[0])
    p=int(np.flatnonzero(a[j]!=b[j])[0])
    rates=[sum(int(h[k])*comb(n,k)*7**k for k in range(n+1))/(13*8**n) for n in (8,11)]
    return dict(mechanisms=pair,first_active_length=j,probe=p,answers=[int(a[j,p]),int(b[j,p])],
                windows=h.tolist(),fresh_disagreement=rates,
                equal_prior_best_mean=1-sum(rates)/4)


def witnesses():
    x=np.array([1,-1,0,0,0,0])
    left,right=(run(x,w,'Dwell') for w in ([0,1],[1,0]))
    check(np.array_equal(left[0],right[0]) and not np.array_equal(left[1],right[1]))
    end=[sensed(move(s,x,'Dwell')[0]) for s in (left,right)]
    p=int(np.flatnonzero(end[0]!=end[1])[0])
    split=[-1]*3+[1]*3
    v=alias([('Yield',[-1,-1,0,0,0,1]),('Yield',[-1,-1,1,-1,0,1])])
    # For Dwell, zero inserted after a collision changes the hold.
    # Agreement through five is exact. Longer words are enumerated over
    # binary idle/advance patterns with each active symbol weighted 7.
    families=[]
    for other in ('Yield','Dwell'):
        pair=[('Direct',split),(other,split)]
        details=alias(pair)
        disagreement=[]
        for n in (8,11):
            total=0
            for word in product((0,1),repeat=n):
                a,b=[sensed(run(np.array(col),word,rule)[0]) for rule,col in pair]
                total+=int((a!=b).sum())*7**sum(word)
            disagreement.append(total/(13*8**n))
        details.update(fresh_disagreement=disagreement,equal_prior_best_mean=1-sum(disagreement)/4)
        families.append(details)
    return dict(memory_prefix=left[0].tolist(),held=[s[1].tolist() for s in (left,right)],
                memory_p=p,memory_answers=[int(a[p]) for a in end],cross_law=families,
                hidden_yield=v)


def calculate():
    return dict(visible=observations(),capacity=information(),masses=merged(),witnesses=witnesses())


if __name__=='__main__':
    start=time.process_time()
    print(json.dumps(calculate(),sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-start,file=sys.stderr)
