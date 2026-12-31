"""Exact volume, purchase and population bounds, independent of learner data."""
from itertools import permutations, product
from math import factorial, log2, ceil
from collections import Counter
from fractions import Fraction as F
import json

N=24*256
W=(19*N+19)//20


def styled():
    # Commands have probabilities 16,12,11,11 divided by 50.
    # The state tracks whether each visible and saved value is still the root.
    depth=Counter({(False,()):1})
    hits=0
    for step in range(24):
        after=Counter()
        for (visible,stack),weight in depth.items():
            after[True,stack]+=16*weight
            after[True,stack+(visible,) if len(stack)<5 else stack]+=12*weight
            if stack:
                after[stack[-1],stack[:-1]]+=11*weight
            else:
                after[visible,stack]+=11*weight
            after[visible,stack]+=11*weight
        depth=after
        assert sum(depth.values())==50**(step+1)
        hits=50*hits+sum(k for (v,s),k in depth.items() if v)
    return F(hits,24*50**24)


def theme_count():
    # A balanced column has three copies of each label. Match to labeled
    # copies, then divide out their permutations. Regular forbidden patterns
    # make each remaining adjacency matrix doubly stochastic after scaling.
    h=factorial(24)//factorial(3)**8
    return ceil(h**3*F(21*18,24*24)**24*4**24)


def rules():
    flags=[sum(1<<p for p in range(256) if p>>j&1) for j in range(8)]
    all_bits=(1<<256)-1
    tables=[]
    for a,b,c in permutations(flags,3):
        for s,t in product([0,all_bits],repeat=2):
            tables.append((a&(b^s))|((~a)&(c^t)))
    assert len(set(tables))==1344 and all(y.bit_count()==128 for y in tables)
    return tables


def counts(tables):
    hist=Counter({0:1,64:34,96:280,128:714,160:280,192:34,256:1})
    for x in tables:
        assert Counter((x^y).bit_count() for y in tables)==hist
    h=Counter({0:1})
    for _ in range(24):
        q=Counter()
        for d,v in h.items():
            for j,n in hist.items():
                q[d+j//32]+=v*n
        h=q
    assert sum(h.values())==1344**24
    return [sum(h[j] for j in range(i+1)) for i in range(193)]


def depth(tables):
    # At each node choose a maximally balanced split, lowest mask first.
    if len(tables)==1:
        return Counter({0:1})
    if len(tables)==2:
        a,b=tables
        assert (a&~b) and (b&~a)
    half=len(tables)//2
    best=0
    yes=[]
    for v in range(256):
        pool=[x for x in tables if x>>v&1]
        score=min(len(pool),len(tables)-len(pool))
        if score>best:
            best=score
            yes=pool
        if score==half:
            break
    assert best>0
    other=set(tables).difference(yes)
    d=depth(yes)+depth(other)
    return Counter({j+1:k for j,k in d.items()})


def binomial_success(d):
    # Each present command independently installs a style with probability
    # 14/25. The event of an installation AND an erroneous prediction has
    # probability 7d/2400, even under opposite timing hypotheses.
    p=7*d
    q=2400-p
    term=q**N
    total=term
    for k in range(1,N-W+1):
        term,remainder=divmod(term*(N-k+1)*p,k*q)
        assert not remainder
        total+=term
    return F(total,2400**N)


def limits(volumes,den,styled_prob,extra):
    # The optimistic CDF grants each codeword its entire ambient ball.
    # The first order is fixed once the display sign is conditioned on.
    cdf=[]
    for v in volumes:
        cdf.append(min(F((1<<(120+extra))*v,den),F(1)))
        if cdf[-1]==1:
            break
    # For a single-contact output the local installation error is at least
    # 1/4, since a single variable has correlation at most 1/2 with a rule.
    assert len(cdf)<48
    value=F(0)
    prior=F(0)
    for d,u in enumerate(cdf):
        value+=(u-prior)*binomial_success(d)
        prior=u
    result={'max_observed95':float(value),'radius_with_full_mass':len(cdf)-1}
    for arbitrary,name in [(False,'individual_rules'),(True,'any_predictor')]:
        unit=styled_prob/(384 if arbitrary else 192)
        # Wrong-timing legal predictors give at least half an error on all
        # styled ticks other than new installations. This exceeds the range
        # used in the proper-template relaxation.
        assert len(cdf)*unit<(styled_prob-F(14,25))/2
        i=int(F(1,20)/unit)
        result[name]=dict(max_expected=float(1-unit*sum(1-z for z in cdf)),
                          max_probability95=float(cdf[i]),radius=i,
                          log2_ball=log2(volumes[i]))
    return result


def run():
    tables=rules()
    volumes=counts(tables)
    n=theme_count()
    f=styled()
    profile=depth(tables)
    assert max(profile)==11 and sum(t&1 for t in tables)==672
    layout=list(range(23))*max(profile)
    assert len(layout)==253 and layout[:8]==list(range(8))
    assert all(len(set(layout[i:i+8]))==len(layout[i:i+8]) for i in range(0,len(layout),8))
    return dict(styled=float(f),theme_lower=n,log2_lower=log2(n),
                minimum_orders=1+ceil((2*n-1).bit_length()/8),
                local_depth=profile,guaranteed_orders=1+(len(layout)+3)//8,
                at16=limits(volumes,n,f,0),later_sign=limits(volumes,n,f,1))


if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':'),sort_keys=True))
