"""Population lower bounds for excess Brier risk. No site, purchase or goal inputs."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations,combinations_with_replacement
from math import comb,lcm,prod
import json

SETS=list(combinations(range(10),3))


def overlap(common,last):
    # Positions with joint flag reads can be counted before drawing any flags.
    A=set(range(3))
    B=set(range(3-common,6-common))
    states={(-1,-1,False):1}
    value=F()
    for n in range(1,19):
        out=Counter()
        for (u,v,shared),w in states.items():
            for z in range(10):
                a=u==-1 and z in A
                b=(v==-1 and z in B) or (last and z==v)
                eq=(a and b) or (not a and not b and shared)
                out[z if a else u,z if b else v,eq]+=w
        states=out
        if n>=12:
            value+=F(sum((1+s)*k for (a,b,s),k in states.items() if min(a,b)>=0),4*10**n)
    return value/7


def cells(gram):
    # Shifted families of three-element sets are lower ideals in sorted coordinates.
    D=lcm(*(x.denominator for x in gram))
    gap=[int(D*(gram[3]-gram[t])) for t in range(3)]
    need=[]
    masks=[]
    for i,b in enumerate(SETS):
        need.append(sum(1<<j for j,a in enumerate(SETS[:i]) if all(y<=x for x,y in zip(b,a))))
        masks.append([sum(1<<j for j,a in enumerate(SETS[:i]) if len(set(b)&set(a))==t)
                      for t in range(3)])
    cost=[None]*121
    checked=0
    def visit(family,start,k,loss):
        nonlocal checked
        checked+=1
        if cost[k] is None or loss<cost[k]:
            cost[k]=loss
        for i in range(start,120):
            if family&need[i]!=need[i]:
                continue
            added=sum((family&masks[i][t]).bit_count()*gap[t] for t in range(3))
            visit(family|1<<i,i+1,k+1,loss+added)
    visit(0,0,0,0)
    q=lcm(*range(1,121))
    costs=[0]+[2*cost[i]*(q//i) for i in range(1,121)]
    # Relax joint realizability of different cells. Allow any cell sizes, even zero.
    best=costs
    lower=[F(best[120],D*q*120)]
    for m in range(2,65):
        best=[min(best[n-j]+costs[j] for j in range(n+1)) for n in range(121)]
        if m.bit_count()==1:
            lower.append(F(best[120],D*q*120))
    return checked,lower


def budget(n,gap,per_route):
    count=3**n
    simple=F()
    sharpened=F()
    for k,c in enumerate(per_route):
        weight=F(comb(n,k)*2**(n-k),count)
        simple+=weight*gap*(1-F(2**k,120))/3
        sharpened+=weight*c/3
    exact=F()
    for one in range(n+1):
        for two in range(n-one+1):
            third=n-one-two
            a,b,_=sorted([one,two,third])
            chance=F(comb(n,one)*comb(n-one,two),count)
            exact+=chance*min(1,F(2**a,120),F(2*2**(a+b),120**2),F(6*2**n,120**3))
    return dict(optional=n,simple_lower=float(simple),excess_lower=float(sharpened),
                mean_quality_upper=float(1-sharpened),exact_function_upper=float(exact))


def ambiguity(G,H):
    # Condition on the full occupancy vector. One representative per permutation class.
    totals=Counter()
    rows=[]
    for t in range(4):
        for b in range((9-3*t)//2+1):
            u=9-3*t-2*b
            counts=[3]*t+[2]*b+[1]*u+[0]*(10-t-b-u)
            ways=comb(10,t)*comb(10-t,b)*comb(10-t-b,u)
            feasible=[set(a) for a in SETS if all(0<=n-int(j in a)<=2
                                                   for j,n in enumerate(counts))]
            pair=Counter()
            freq=Counter()
            for i,a in enumerate(feasible):
                for q in feasible:
                    if all(0<=n-int(j in a)-int(j in q)<=1 for j,n in enumerate(counts)):
                        pair[len(a&q)]+=1
                        freq[i]+=1
            size=pair.total()
            if not size:
                continue
            mass=F(ways*size,120**3)
            cross=Counter()
            for i,m in freq.items():
                for j,n in freq.items():
                    cross[len(feasible[i]&feasible[j])]+=m*n
            def avg(M,tab):
                return sum(h*M[j] for j,h in tab.items())/tab.total()
            var=(G[3]+2*avg(G,pair))/3-avg(G,cross)
            diff=2*(G[3]-H[3]+2*(avg(G,pair)-avg(H,pair)))/3
            miss=prod(F(3-h,3) for h in counts)
            totals.update(mass=mass,single_format=mass*var,distinct_keys=mass*diff/4,
                          missed_revise=mass*miss,coverage_law=mass*diff*miss/(2*(1+miss)))
            rows.append(dict(multiplicity_321=[t,b,u],worlds=ways*size,
                             per_vector=size,single_format=float(var)))
    if totals['mass']!=1:
        raise ValueError('occupancy partition')
    return dict(rows=rows,**{k:float(v) for k,v in totals.items()})


def separable():
    # Each two-bit field accumulates at most three occurrences, hence no carries.
    index={p:2*i for i,p in enumerate(combinations(range(10),2))}
    mask=[sum(1<<index[p] for p in combinations(a,2)) for a in SETS]
    signatures={a+b+c for a,b,c in combinations_with_replacement(mask,3)}
    if len(signatures)!=comb(122,3):
        raise ValueError('alias')
    return len(signatures)


def result():
    G=[overlap(i,False) for i in range(4)]
    H=[overlap(i,True) for i in range(4)]
    checked,risk=cells(G)
    return dict(gram=list(map(float,G)),mixed=list(map(float,H)),families=checked,
                route_risk=list(map(float,risk)),pair_signatures=separable(),
                limits={str(n):budget(n-1,G[3]-G[2],risk) for n in (16,32)},
                restricted=ambiguity(G,H))


if __name__=='__main__':
    print(json.dumps(result(),sort_keys=True,separators=(',',':')))
