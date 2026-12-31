"""Finite information bounds on fixed sessions. Only integer arithmetic for certificates."""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from math import comb, perm, factorial
if __package__:
    from . import connectivity
else:
    import connectivity

SCALE=10**13


def ln_bounds(a,b):
    # ln(a/b) = 2 atanh((a-b)/(a+b)) for b<=a<=2b.
    assert b<=a<=2*b
    z=Q(a-b,a+b)
    low=2*sum(z**(2*i+1)/(2*i+1) for i in range(16))
    return low,low+2*z**33/(33*(1-z*z))


LO,HI=ln_bounds(2,1)


@lru_cache(None)
def log_bounds(a):
    assert a>0
    k=a.bit_length()-1
    lo,hi=ln_bounds(a,1<<k)
    return k*SCALE+(lo*SCALE)//HI,k*SCALE+(hi*SCALE)//LO+1


def entropy(counts):
    # Return enclosing integer multiples of 1/SCALE bits.
    vals=[w for w in counts if w]
    z=sum(vals)
    a,b=log_bounds(z)
    return (a-(sum(w*log_bounds(w)[1] for w in vals)+z-1)//z,
            b-sum(w*log_bounds(w)[0] for w in vals)//z)


@lru_cache(None)
def transitions(used,state,fill):
    # s benches are in saturated components, t lists free tree component sizes.
    s,t=state
    q=Counter()
    def put(bit,k,m,drop,add=()):
        if k:
            z=tuple(sorted([v for i,v in enumerate(t) if i not in drop]+list(add)))
            q[bit,(m,z)]+=k
    if fill:
        put(0,comb(s,2)-used+sum(v-1 for v in t),s,())
        for i,v in enumerate(t):
            put(1,comb(v-1,2)+v*s,s+v,(i,))
    else:
        put(0,sum(comb(v,2) for v in t)-used,s,())
    for i,j in combinations(range(len(t)),2):
        put(1,t[i]*t[j],s,(i,j),(t[i]+t[j],))
    assert all(w>0 for w in q.values()) and sum(q.values())==45-used
    return list(q.items())


def double(s,used):
    # An edge used twice yields the number of fresh endpoints.
    for v,count in enumerate((comb(s,2)-used,s*(10-s),comb(10-s,2))):
        if count:
            yield v,(s+v,(1,)*(10-s-v)),count


def consecutive(k,fill=True):
    z=Counter({(0,(0,(1,)*10)):1})
    for used in range(k):
        zz=Counter()
        for (hist,(sat,_)),wt in z.items():
            for v,state,num in double(sat,used):
                zz[hist*3+v,state]+=num*wt
        z=zz
    for used in range(k,14-k):
        zz=Counter()
        for (hist,state),wt in z.items():
            for (bit,after),count in transitions(used,state,fill):
                zz[hist*2+bit,after]+=count*wt
        z=zz
    actual=Counter()
    for (hist,state),weight in z.items():
        actual[hist]+=weight
    assert perm(45,14-k)==sum(actual.values())
    return len(actual),entropy(actual.values())


def mean_rank(d,k):
    # Subtract the expected number of free tree components by Cayley's formula.
    t=Q(0)
    for j in range(1,min(d+1,10)+1):
        rest=d-j+1
        trees=1 if j==1 else j**(j-2)
        t+=Q(comb(10,j)*trees*comb(comb(10-j,2),rest)*comb(rest,k),comb(45,d)*comb(d,k))
    return 10-t


@lru_cache(None)
def masses(d,k):
    if not d:
        return {(0,(1,)*10):1}
    out=Counter()
    for state,wt in masses(d-1,min(k,d-1)).items():
        if k<d:
            for (_,t),num in transitions(d-1,state,True):
                out[t]+=wt*num
        else:
            for _,t,num in double(state[0],d-1):
                out[t]+=wt*num
    return out


@lru_cache(None)
def dist(d,k):
    bins=Counter()
    for (v,t),w in masses(d,k).items():
        bins[10-len(t)]+=w
    den=perm(45,d)
    assert sum(bins.values())==den
    assert sum(w*i for i,w in bins.items())==mean_rank(d,k)*den
    return [bins[j] for j in range(11)]


@lru_cache(None)
def bound(d,k,repeat):
    pre=dist(d,k)
    post=dist(d+1-repeat,k+repeat)
    num=total=0
    for a,b in zip(pre,post):
        a*=1 if repeat else 45-d
        num+=a-b
        assert 0<=num<=a
        if a:
            total+=a*entropy((num,a-num))[1]
    return (total+sum(post)-1)//sum(post)


def envelopes(d=0,k=0):
    if d+k==14:
        return [(0,'')]
    return [(v+bound(d,k,j),'nr'[j]+t) for j in (0,1) if j==0 or d>k
            for v,t in envelopes(d+1-j,k+j)]


def integer_floor_error(gap):
    # Fano with at most twice P(45,24)/10! output behaviors.
    # Return a certified lower bound on error on a grid of width 1e-5.
    width=100000
    lo,hi=0,width//2
    while hi-lo>1:
        m=(lo+hi)//2
        ex=entropy((m,width-m))[1]
        if width*ex+101*m*SCALE < gap*width:
            lo=m
        else:
            hi=m
    return lo/width


def report():
    t,b=connectivity.count()
    den=comb(45,24)
    three=sum(comb(10,i)*t[i][24] for i in range(8,11))
    two=sum(comb(10,i)*b[i][24] for i in range(8,11))
    physical=log_bounds(perm(45,24))[0]-log_bounds(factorial(10))[1]
    rare=comb(10,4)+comb(10,5)//2*25
    reduced=(den-three-rare)*log_bounds(900000)[1]+rare*log_bounds(10000000)[1]
    reserve=physical-(reduced+den-1)//den
    limit=(Q(three)+Q(two-three,2)+Q(den-two,8))/den
    iso=comb(10,2)*comb(28,24)
    isolated_edge=comb(10,2)*comb(28,23)
    same=Q(factorial(10),perm(45,24))
    prefix=(Q(1,24**5)+Q(perm(7,3),perm(24,3)*7**5))/2
    graph=dict(denominator=den,three=three,biconnected=two,triangle_free=rare,
               unambiguous=three/den,donor_only_limit=float(limit),
               donor_only_expected_bit_error_floor=float((1-limit)*prefix/24),
               fill_pair_collision=float(same*(1-Q(iso+isolated_edge,2*den))),
               reserve_pair_lower=float(same*(three-Q(iso,2)+2*(two-three)+8*(den-two))/den),
               reserve_pair_upper=float(same*(three+(den-three-rare)*900000+rare*10000000)/den))
    supports,hr=consecutive(0,False)
    scores=[consecutive(k) for k in range(8)]
    env=sorted(envelopes(),reverse=True)
    c=scores[4][1][0]
    best=[pattern for upper,pattern in env if upper>=c]
    assert set(best)=={p+'nr'*(i-2)+'n'*(14-2*i) for p in ('nrnr','nnrr') for i in (4,5)}
    assert scores[5][1][1]<c
    def dec(x):
        return [v/SCALE for v in x]
    def certificate(h,r):
        gap=h-14*r[1]
        assert gap>0
        return dict(min_behavior_bits=h/SCALE,shortfall_at_16=gap/SCALE,
                    error_probability_at_16=integer_floor_error(gap),
                    min_purchases=2+(h+r[1]-1)//r[1])
    return dict(graph=graph,reserve=dict(outputs=supports,bits=dec(hr),fixed=certificate(reserve,hr)),
                fill=dict(leading_doubles=[dict(k=k,outputs=u,bits=dec(h)) for k,(u,h) in enumerate(scores)],
                          patterns=len(env),screened_upper=env[4][0]/SCALE,
                          contenders=best,all_distinct_fixed=certificate(physical,scores[0][1]),
                          min_fixed_purchases=2+(physical+scores[4][1][1]-1)//scores[4][1][1]))


if __name__=='__main__':
    import json
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
