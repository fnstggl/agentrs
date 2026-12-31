"""Behavioral witnesses and exact two-candidate limits for synthetic alignments."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb,log2
import json

if __package__:
    from .noisy_ceiling import score
else:
    from noisy_ceiling import score


def difficult(j=3):
    return tuple(((2,3),)*j+((x,4),)+((2,3),)*(7-j) for x in (2,3))


def calibrate(ask):
    # ask returns a clean signed 12-tuple, with no feedback within a word.
    prices=[]
    sign=0
    def read(w):
        nonlocal sign
        prices.append(w+[w[-1]]*(12-len(w)))
        y=ask(prices[-1])
        v=y[len(w)-1]
        if not sign and v:
            sign=1 if v>0 else -1
        return sign*v
    counts=[read([x]*12) for x in range(9)]
    counts.append(16-sum(counts))
    if sum(counts)!=16 or min(counts)<0 or max(counts)>8:
        raise ArithmeticError('multiplicities')
    def before(a,b):
        x,i=a
        y,j=b
        if x==y:
            return i<j
        n=counts[y]-j+1
        return i+n<=8 and read([x]*i+[y]*n)==i+n
    def sort(a):
        if len(a)<2:
            return a
        t=len(a)//2
        l,r=sort(a[:t]),sort(a[t:])
        out=[]
        while l and r:
            out.append((l if before(l[0],r[0]) else r).pop(0))
        return out+l+r
    ordered=sort([(x,i+1) for x,n in enumerate(counts) for i in range(n)])
    pairs=tuple(tuple(sorted((a[0],b[0]))) for a,b in zip(ordered[::2],ordered[1::2]))
    probe=[a for a,b in pairs]+[next(x for x in range(10) if x not in pairs[-1])]
    mode=8-read(probe)
    if mode not in (0,1):
        raise ArithmeticError('law')
    return pairs,mode,sign,prices


def binary_error(h):
    # Equal priors. h independent uses of a unit-shift noise channel.
    return F(sum(comb(h,i)*(1<<min(i,h-i)) for i in range(h+1)),2*4**h)


def convolution(a,b):
    z=Counter()
    for j,v in a.items():
        for k,w in b.items():
            z[j+k]+=v*w
    return z


def pair_count(mode):
    # A and B differ only on the fourth reference slot.
    A,B=difficult()
    @cache
    def advance(state,x):
        def one(sig,r):
            q=[0]
            for j,p in enumerate(r):
                q.append(max(q[-1],sig[j+1]-mode,sig[j]+int(x in p)))
            return tuple(q)
        s=one(state[0],A)
        t=one(state[1],B)
        if abs(s[-1]-t[-1])>1:
            raise ArithmeticError('nonunit gap')
        return (s,t),int(s[-1]!=t[-1])
    initial=((0,)*9,)*2
    letters=((2,1),(3,1),(4,1),(0,7))
    words=Counter({(initial,0):1})
    for i in range(12):
        nxt=Counter()
        for (st,h),n in words.items():
            for x,m in letters:
                end,b=advance(st,x)
                nxt[end,h+b]+=n*m
        words=nxt
    hist=Counter()
    for (st,h),n in words.items():
        hist[h]+=n
    if sum(hist.values())!=10**12 or max(hist)>5:
        raise ArithmeticError('reset')
    # Fresh iid/copy mixture, transition numerators 4 per fresh stroke
    # and 10 additional counts for an exact repeat, denominator 50.
    states=Counter({(initial,None):1})
    loss=[]
    for i in range(22):
        nxt=Counter()
        total=0
        for (st,last),n in states.items():
            for x,m in letters:
                weight=n*(m if last is None else 4*m+10*(x==last))
                end,b=advance(st,x)
                nxt[end,x]+=weight
                total+=weight*b
        states=nxt
        den=10*50**i
        if sum(states.values())!=den:
            raise ArithmeticError('fresh mass')
        loss.append(F(total,den))
    if any(loss[:7]) or not loss[7]:
        raise ArithmeticError('shortest separator')
    D=sum(loss)/22
    out=dict(free_word_h=[hist[i] for i in range(6)],fresh_difference=float(D))
    dist=Counter({0:1})
    for i in range(1,31):
        dist=convolution(dist,hist)
        if i in (14,30):
            risk=sum(p*binary_error(j) for j,p in dist.items())/10**(12*i)
            out[str(i+2)]=dict(uniform_exact_error=float(risk),
                               uniform_tick_error=float(risk*D),
                               adaptive_exact_lower=float(binary_error(5*i)),
                               adaptive_tick_lower=float(binary_error(5*i)*D))
    return out


def report():
    ref=((2,3),)*8
    A,B=difficult()
    control=[[*score([2]*8+[4],ref,m)] for m in (0,1)]
    return dict(bindings=45**8,bits=log2(45**8),controls=control,
                hidden_slot=4,pair=[A,B],Skip=pair_count(0),Edit=pair_count(1))


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
