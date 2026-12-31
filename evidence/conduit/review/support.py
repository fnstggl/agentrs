"""Finite counts for the public five-layer path prior, no pilot inputs."""
from collections import Counter
from fractions import Fraction as F
from itertools import product,permutations,combinations
from math import comb, factorial, log2, prod
import json
if __package__:
    from .paths import (CUTS,ROUTES,NATURAL,LAWS,FULL,check,hop,edge,decode,
                        footprint,replay,separator,class_order)
else:
    from paths import (CUTS,ROUTES,NATURAL,LAWS,FULL,check,hop,edge,decode,
                       footprint,replay,separator,class_order)


def action(perm,exchange,rev):
    # At the interior vertices a missing arc from j to j-1 fixes each
    # following permutation once we know the first.
    tracks=[tuple(perm)]
    for _ in range(3):
        tracks.append(tuple((tracks[-1][(j+1)%3]-1)%3 for j in range(3)))
    p=[]
    for i,j,d in map(decode,NATURAL):
        if not i:
            target=(j+d)%3
            u=tracks[0][target]
            bit=d ^ (exchange>>target&1)
            value=edge(i,u-bit,bit)
        elif i==4:
            bit=d ^ (exchange>>(3+j)&1)
            value=edge(i,tracks[-1][j],bit)
        else:
            t=tracks[i-1][j]
            value=edge(i,t,(tracks[i][(j+d)%3]-t)%3)
        if rev:
            a,b,c=decode(value)
            value=edge(4-a,-b-c,c)
        p.append(value)
    return tuple(p)


def symmetry():
    terms=set(map(frozenset,ROUTES))
    lines=Counter(e for t in terms for e in t)
    count=Counter(pair for t in terms for pair in combinations(sorted(t),2))
    check(len(terms)==96 and lines==Counter({i:16 for i in NATURAL}),'routes')
    adj=[set() for _ in NATURAL]
    for u,v in combinations(NATURAL,2):
        i,j,d=decode(u)
        l,k,_=decode(v)
        check((count[u,v]==8)==(l==i+1 and k==(j+d)%3),'coactivity')
        if count[u,v]==8:
            adj[u].add(v)
            adj[v].add(u)
        if i in (0,4) and l in (0,4):
            check(bool(count[u,v])==(i!=l),'end groups')
    check([len(t) for t in adj]==[2]*6+[4]*18+[2]*6,'degrees')
    for p in ROUTES:
        check(sum(len(set(p)-set(t))==1 for t in terms)==2,'one-edge neighbors')
    count_orbit={}
    for law in LAWS:
        images={action(perm,k,r) for perm in permutations(range(3)) for k in range(64)
                for r in range(2 if law=='Through' else 1)}
        check(all(footprint(law,p)==footprint(law,NATURAL) for p in images),'symmetries')
        count_orbit[law]=len(images)
    return count_orbit


def accumulate(steps,source):
    v=Counter({(source,0):1})
    for _ in range(steps):
        out=Counter()
        for (state,w),ways in v.items():
            for mask in range(64):
                out[hop(state,mask),w+mask.bit_count()]+=ways
        v=out
    return v


def activation():
    early=accumulate(2,7)
    late=[accumulate(3,t) for t in range(8)]
    cnt=Counter()
    joint=Counter()
    for (s,i),n in early.items():
        for (t,j),m in late[s].items():
            if t:
                cnt[i+j]+=n*m
                joint[i,j]+=n*m
    # For the same wiring under Through and Staged, an independent tick
    # compares two independent early sets against the same late suffix.
    dist={s:sum(early[s,i] for i in range(13)) for s in range(8)}
    late_ok={s:sum(v for (t,_),v in late[s].items() if t) for s in range(8)}
    # A suffix accepting both is counted by inclusion-exclusion on their union.
    both=sum(dist[s]*dist[t]*(late_ok[s]+late_ok[t]-late_ok[s|t])
             for s,t in product(range(8),repeat=2))
    p=F(sum(cnt.values()),1<<30)
    delta=2*(p-F(both,1<<42))
    check(cnt[5]==96 and comb(30,24)-cnt[24]==len(CUTS)==38,'minimal cases')
    return p,delta,[cnt[i] for i in range(31)],joint


def count_forced():
    # Open the five contacts of a non-path. Count satisfying extensions
    # under all 25 other fair bits. Take the worst conditional miss rate.
    # Cache each reachable-set vector transition on the prefix of a candidate.
    transitions={}
    for s,b in product(range(8),range(64)):
        transitions[s,b]=Counter(hop(s,m) for m in range(64) if m&b==b)
    cache={():{7:1}}
    def ways(prefix):
        if prefix not in cache:
            out=Counter()
            for s,n in ways(prefix[:-1]).items():
                for v,c in transitions[s,prefix[-1]].items():
                    out[v]+=c*n
            cache[prefix]=out
        return cache[prefix]
    worst=(1<<25,None)
    true=0
    for forced in combinations(NATURAL,5):
        masks=[0]*5
        for e in forced:
            masks[e//6]|=1<<(e%6)
        miss=0
        for s,c in ways(tuple(masks[:4])).items():
            miss+=transitions[s,masks[-1]][0]*c
        if not miss:
            true+=1
        else:
            worst=min(worst,(miss,forced))
    check(true==96,'only paths force')
    return worst


def uniform_limit(size,k,p):
    # Average over the iid fair-mask schedule. At each possible transcript,
    # expected mass exactly decoded cannot exceed its probability or 1/size.
    return sum(comb(k,h)*min(F(1,size),p**h*(1-p)**(k-h)) for h in range(k+1))


def limits(law,sym,p,separation):
    size=factorial(30)//sym
    width=8 if law=='Through' else 7
    info=-(float(p)*log2(float(p))+float(1-p)*log2(float(1-p)))
    risk=F(1) if law=='Through' else F(15,16)*F(4,5)
    out={}
    for n in (16,32):
        k=width*(n-2)
        leaves=1<<k
        bounded=min(F(1),F(leaves,size))
        random=uniform_limit(size,k,p)
        # Conditional sizes m are equiprobable. For two independent draws
        # the disagreement is at most twice the best expected prediction risk.
        out[n]=dict(informative_bits=k,max_distinguishable=min(leaves,size),
                    exact_ceiling=float(bounded),uniform_exact_ceiling=float(random),
                    uniform_min_conditional_bits=max(0.,log2(size)-k*info),
                    min_mean_survivors=max(1.,size/leaves),
                    any_mean_score_ceiling=float(1-risk*separation*(1-bounded)/2),
                    uniform_mean_score_ceiling=float(1-risk*separation*(1-random)/2))
    return dict(aliases=sym,classes=size,bits=log2(size),
                earliest_possible_orders=2+((size-1).bit_length()+width-1)//width,
                caps=out)


def fixed_marginal(joint,old,current):
    # For two chosen masks integrate over a fresh random permutation.
    # An arbitrary set of 12 positions goes to the early layers. Partition
    # by membership in both, only old, only current or neither.
    u=old.bit_count()
    v=current.bit_count()
    c=(old&current).bit_count()
    cells=(c,u-c,v-c,30-u-v+c)
    total=F()
    for b,left,right in product(*(range(min(12,n)+1) for n in cells[:3])):
        last=12-b-left-right
        if 0<=last<=cells[3]:
            ways=prod(comb(n,k) for n,k in zip(cells,(b,left,right,last)))
            i=b+left
            j=v-b-right
            total+=F(ways*joint[i,j],comb(12,i)*comb(18,j))
    return total/comb(30,12)


def fixed_bound(kind,orders):
    """Bound on independent random wiring for a fixed nonadaptive design.

    Exclude the anchors. Never condition on an adaptively chosen transcript.
    """
    check(kind in LAWS and all(len(o)==8 for o in orders),'fixed order length')
    p,delta,c,joint=activation()
    marginals=[]
    # Integer weights approximate surprise differences. Exact rational
    # counting below is valid for ANY nonnegative integer choices of weights.
    seen={}
    for w in orders:
        if kind=='Through':
            marginals.extend(F(c[m.bit_count()],comb(30,m.bit_count())) for m in w)
        else:
            for u,v in zip(w,w[1:]):
                key=u.bit_count(),v.bit_count(),(u&v).bit_count()
                if key not in seen:
                    seen[key]=fixed_marginal(joint,u,v)
                marginals.append(seen[key])
    probs=[min(v,1-v) for v in marginals if v not in (0,1)]
    weights=[min(30,round(3*log2(float((1-q)/q)))) for q in probs]
    bins=[1]
    for w in weights:
        right=[0]*w+bins
        bins=[i+j for i,j in zip(bins+[0]*w,right)]
    size=factorial(30)//(768 if kind=='Through' else 384)
    budget=sum((v*w for v,w in zip(probs,weights)),F())*size
    check(budget.denominator==1,'integer class counts')
    budget=int(budget)
    max_unique=bins[0]
    for i,count in enumerate(bins[1:],1):
        used=min(count,budget//i)
        max_unique+=used
        budget-=i*used
    return dict(nonconstant_bits=len(probs),classes=size,max_distinguishable=min(size,max_unique),
                success=min(1.,max_unique/size))


def run():
    sym=symmetry()
    p,delta,counts,joint=activation()
    worst,t=count_forced()
    # The lower bound uses at least eight exclusive routes per direction.
    sep=F(2*worst,13*(1<<25))
    timing=separator('Through',NATURAL,'Staged',NATURAL)
    alt=list(NATURAL)
    alt[0],alt[1]=1,0
    code=class_order()
    check(len(set(tuple(m>>i&1 for m in code) for i in range(8,30)))==22,'single ids')
    check(all(FULL.bit_count()-m.bit_count()<=5 for m in code[:6]),'forced prefix')
    check(all(not all(m>>i&1 for m in code[:6]) for i in range(8,30)),'control separation')
    return dict(routes=len(ROUTES),min_cuts=len(CUTS),active_by_weight=counts,
                activation=str(p),same_wiring_disagreement_iid=str(delta),
                same_wiring_full_mean=float((p+15*F(4,5)*delta)/16),
                forced_nonpath_worst=dict(misses=worst,extensions=1<<25,contacts=t),
                separation=str(sep),limits={law:limits(law,k,p,sep) for law,k in sym.items()},
                classifier=code,shortest_timing=timing,
                swap01={k:separator(k,NATURAL,k,alt) for k in LAWS})


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
