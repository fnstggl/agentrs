"""Bit-coded trace checks and compatible alternatives. Synthetic laws only."""
from collections import Counter
from itertools import combinations
from random import Random
if __package__:
    from . import mix
else:
    import mix

K=tuple(combinations(range(10),2))
OPEN=[[0]*14,[1]+[0]*13]
SEEDS=range(503511521,503511553)


def response(rule,word,fill):
    spare=[1<<i for i in range(10)]
    bits=[]
    for role in word:
        if role==0:
            bits.append(0)
            continue
        a,b=rule[role-1]
        left,right=spare[a],spare[b]
        if left==right and (not fill or not left):
            bits.append(0)
            continue
        bits.append(1)
        merged=0 if not left or not right or left==right else left|right
        rows=left|right
        while rows:
            j=rows&-rows
            spare[j.bit_length()-1]=merged
            rows-=j
    return bits


def probe(rule,fill,flip=False):
    x,y=[],[]
    for j in range(32):
        word=OPEN[j] if j<2 else mix.buy(x,y)[0]
        assert len(word)==14 and all(type(v) is int and 0<=v<=24 for v in word)
        y.append([v^int(flip) for v in response(rule,word,fill)])
        x.append(word)
    return x,[[v^int(flip) for v in row] for row in y]


def split(a,b,fill):
    roles=list(range(1,len(a)+1))
    if fill:
        for n in (2,3):
            for ids in combinations(roles,n):
                word=[c for v in ids for c in [v,v]]
                if response(a,word,True)!=response(b,word,True):
                    return word
        return None
    basis=[i for i,v in zip(roles,response(a,roles,False)) if v]
    if not all(response(b,basis,False)):
        return basis
    for e in roles:
        if e in basis:
            continue
        if response(b,basis+[e],False)[-1]:
            return basis+[e]
        for f in basis:
            word=[k for k in basis if k!=f]+[e]
            if response(a,word,False)!=response(b,word,False):
                return word
    return None


def changes(rule):
    for i,j in combinations(range(24),2):
        out=list(rule)
        out[i],out[j]=out[j],out[i]
        yield out
    for e in K:
        if e not in rule:
            for i in range(24):
                yield rule[:i]+[e]+rule[i+1:]


def hidden(witnesses,seed,a,b,w,fill,n):
    if str(n) in witnesses:
        return
    x,_=probe(a,fill)
    t,_=probe(b,fill)
    assert x[:n]==t[:n] and len(w)<=14
    # Extend by nonidle repetitions to 24 positions without changing the prefix.
    examples=[response(r,w,fill) for r in (a,b)]
    assert examples[0]!=examples[1]
    witnesses[str(n)]=dict(seed=seed,assignment=a,alternate=b,separating=w,labels=examples)


def inspect(fill,seeds=SEEDS):
    totals=Counter()
    witnesses={}
    for seed in seeds:
        a=Random(seed).sample(K,24)
        x,y=probe(a,fill,seed%2)
        has=set()
        for b in changes(a):
            totals['alternatives']+=1
            n=next((j for j in range(2,32) if response(b,x[j],fill)!=y[j]),32)
            if n<16:
                continue
            w=split(a,b,fill)
            for cap in (16,32):
                if n<cap:
                    continue
                category=('distinct_' if w else 'equivalent_')+str(cap)
                has.add(category)
                totals[category]+=1
                if w:
                    hidden(witnesses,seed,a,b,w,fill,cap)
        totals.update('instances_'+k for k in has)
    return dict(devices=len(seeds),totals=totals,witnesses=witnesses)


def extra():
    # Found by searching for a counterexample, kept outside the frequency panel.
    seed=503512139
    a=Random(seed).sample(K,24)
    b=a.copy()
    b[15]=(4,9)
    assert len(set(b))==24
    x,y=probe(a,True)
    assert probe(b,True)==(x,y)
    witness={}
    hidden(witness,seed,a,b,split(a,b,True),True,32)
    return witness['32']


if __name__=='__main__':
    import json
    print(json.dumps(dict(reserve=inspect(False),fill=inspect(True),extra=extra()),
                     separators=(',',':'),sort_keys=True))
