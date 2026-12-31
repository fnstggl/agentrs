"""Conditional exact balanced counts and medoid, with a bounded local fallback."""
from functools import lru_cache
from collections import Counter
from itertools import permutations,product
import math
import numpy as np

LIMIT=300000


@lru_cache(maxsize=1)
def dictionary():
    rows=[p+q for p in permutations(range(8),3) for q in product(range(2),repeat=2)]
    a,b,c,s,t=np.asarray(rows).T[:,:,None]
    x=np.arange(256)
    table=np.where((x>>a)&1,((x>>b)&1)^s,((x>>c)&1)^t)
    cost=[(1<<(2*i))|(1<<(16+2*j))|(1<<(32+2*k)) for i,j,k,_,_ in rows]
    return rows,table,cost


def infer(x,y):
    if len(x)!=len(y) or not 1<=len(x)<=32:
        raise ValueError('orders')
    _,table,_=dictionary()
    choices={m:np.ones((24,1344),bool) for m in (1,2)}
    shift=y[0][0]
    possible=255
    root=True
    for word,answers in zip(x,y,strict=True):
        if len(word)!=8 or len(answers)!=8:
            raise ValueError('length')
        stack=[None]
        for (command,palette),observed in zip(word,answers,strict=True):
            if not (0<=palette<256 and 0<=command<50 and observed in (0,1)):
                raise ValueError('token')
            value=observed^shift
            possible&=palette if value else ~palette
            if command<48:
                if command>=24:
                    stack.append(None)
                stack[-1]=(command%24,palette)
            elif command==48:
                stack.pop()
            if not 1<=len(stack)<=6:
                raise ValueError('scope')
            if stack[-1] is None:
                root&=((palette&1)==value)
            else:
                key,old=stack[-1]
                choices[1][key]&=table[:,old]==value
                choices[2][key]&=table[:,palette]==value
    if possible:
        return (possible&-possible).bit_length()-1,{}
    feasible={m:[np.flatnonzero(d).tolist() for d in sets]
              for m,sets in choices.items() if root and sets.any(1).all()}
    if not feasible:
        raise ValueError('no local fit')
    return None,feasible


def distances(mass):
    """Total Hamming errors over 256 palettes and weighted possible rules."""
    _,table,_=dictionary()
    n=sum(mass.values())
    keys=sorted(mass)
    matrix=table[keys]
    w=np.asarray([mass[i] for i in keys],dtype=object if n>1<<52 else np.int64)
    yes=w@matrix
    err=yes.sum()+matrix@(n-2*yes)
    return dict(zip(keys,map(int,err)))


def local(choices):
    out=[]
    for options in choices:
        cost=distances({i:1 for i in options})
        out.append(min(options,key=cost.__getitem__))
    return out


def exact(choices,limit):
    _,_,units=dictionary()
    order=sorted(range(24),key=lambda i:len(choices[i]))
    groups=[]
    for i in order:
        item={}
        for candidate in choices[i]:
            item.setdefault(units[candidate],[]).append(candidate)
        groups.append(item)
    start=(1<<48)-1
    work=dict(limit=limit,checks=0,states=0,forward=0,projection=0)
    # Each of 24 two-bit integer counters starts at 3. Subtract one
    # from each of three different roles after testing for positive capacity.
    @lru_cache(maxsize=None)
    def count(k,budget):
        work['states']+=1
        if k==24:
            if budget:
                raise ValueError('quota')
            return 1
        any_bit=budget|(budget>>1)
        total=0
        for use,ids in groups[k].items():
            if work['checks']>=limit:
                raise OverflowError
            work['checks']+=1
            if use&any_bit==use:
                total+=len(ids)*count(k+1,budget-use)
        return total

    try:
        total=count(0,start)
    except OverflowError:
        count.cache_clear()
        return None,dict(work,solutions=None)
    work['solutions']=total
    if not total:
        count.cache_clear()
        return None,work

    def next_states(k,room,phase):
        permitted=room|(room>>1)
        for use,ids in groups[k].items():
            work[phase]+=1
            if use&permitted==use and count(k+1,room-use):
                yield room-use,ids

    # Prefix mass times suffix count is the marginal for each signed row.
    prefix=Counter({start:1})
    scores=[]
    for k in range(24):
        marginal=Counter()
        updated=Counter()
        for room,ways in prefix.items():
            for rest,ids in next_states(k,room,'forward'):
                mass=ways*count(k+1,rest)
                for i in ids:
                    marginal[i]+=mass
                updated[rest]+=ways*len(ids)
        if sum(marginal.values())!=total:
            raise ValueError('normalization')
        scores.append(distances(marginal))
        prefix=updated

    # Project onto the entire balanced class by the same capacity recursion.
    selected={}
    @lru_cache(maxsize=None)
    def minimum(k,room):
        if k==24:
            return 0
        terms=[]
        for rest,ids in next_states(k,room,'projection'):
            i=min(ids,key=scores[k].__getitem__)
            terms.append((scores[k][i]+minimum(k+1,rest),i,rest))
        cost,i,rest=min(terms)
        selected[k,room]=(i,rest)
        return cost

    work['loss_sum']=minimum(0,start)
    work['survivors']=[len(scores[order.index(i)]) for i in range(24)]
    room=start
    picks=[0]*24
    for k,key in enumerate(order):
        picks[key],room=selected[k,room]
    count.cache_clear()
    minimum.cache_clear()
    selected.clear()
    return picks,work


def solve(x,y):
    single,sets=infer(x,y)
    if single is not None:
        return [0,[single]],dict(status='single',fallback=False,balanced=None,singles=8)
    work=dict(singles=8,local={},modes={})
    candidates={}
    for m,choices in sets.items():
        work['local'][str(m)]=list(map(len,choices))
        candidates[m],w=exact(choices,LIMIT)
        work['modes'][str(m)]=w
    counts={m:work['modes'][str(m)]['solutions'] for m in sets}
    fallback=any(v is None for v in counts.values())
    if fallback:
        mode=max(sets,key=lambda m:math.prod(map(len,sets[m])))
        chosen=local(sets[mode])
    else:
        mode=max(counts,key=counts.get)
        if not counts[mode]:
            raise ValueError('no feasible balanced theme')
        chosen=candidates[mode]
    rows=dictionary()[0]
    theme=[list(rows[i]) for i in chosen]
    balance=all(sorted(r[j] for r in theme)==[i//3 for i in range(24)] for j in range(3))
    if not fallback and not balance:
        raise ValueError('output balance')
    return [mode,theme],dict(work,ids=chosen,timing=mode,balanced=balance,fallback=fallback,
                            status='local' if fallback else 'exact')
