"""Identification and noisy decision limits on six-item precedence systems."""
from itertools import permutations, combinations
from fractions import Fraction as F
from math import comb, factorial, log2
from collections import Counter
import json

EDGES=tuple(permutations(range(6),2))


def advance(state,edge,promote):
    """Represent each earlier item's strict successors by a six-bit word."""
    a,b=edge
    old=1<<a
    hit=bool(state[b]&old)
    if hit and not promote:
        return state,True
    if hit:
        state=tuple(row&~old for row in state)
    extra=state[b]|1<<b
    return tuple(r|extra if i==a or r&old else r for i,r in enumerate(state)),hit


def run(edges,promote):
    state=(0,)*6
    out=0
    for edge in edges:
        state,v=advance(state,edge,promote)
        out=2*out+v
    return out


def canonical(ask):
    """Recover from exact noiseless reset prefixes of up to four tokens.

    ask maps a tuple of tokens to the last true conflict bit. This is a
    mathematical oracle construction, with no finite sample guarantee.
    """
    keys=tuple(range(30))
    inv={}
    for x in keys:
        if x in inv:
            continue
        candidates=[y for y in keys if y not in inv and x!=y]
        v=next(y for y in candidates if ask((x,y)))
        inv[x]=v
        inv[v]=x
    promote=bool(ask((0,inv[0],0)))
    ids=[x for x in keys if x<inv[x]]
    graph={i:{} for i in ids}
    for i,j in combinations(ids,2):
        for k in (j,inv[j]):
            if any(ask((i,k,v)) for v in keys if v not in (i,k,inv[i],inv[k])):
                graph[i][j]=int(k!=j)
                graph[j][i]=int(k!=j)
                break
    stars=[s for s in combinations(ids,5)
           if all(j in graph[i] for i,j in combinations(s,2))]
    if len(stars)!=6:
        raise ValueError('stars')
    undirected={i:tuple(k for k,s in enumerate(stars) if i in s) for i in ids}
    signed={ids[0]:undirected[ids[0]]}
    pending=[ids[0]]
    while pending:
        i=pending.pop()
        a,b=signed[i]
        for j,reverse in graph[i].items():
            if j in signed:
                continue
            u,v=undirected[j]
            signed[j]=(u,v) if bool(b==u or v==a)!=bool(reverse) else (v,u)
            pending.append(j)
    for i in ids:
        signed[inv[i]]=signed[i][::-1]
    e=tuple(signed[i] for i in keys)
    if promote:
        w=tuple(e.index(t) for t in ((2,0),(1,0),(0,1),(0,2)))
        if ask(w):
            e=tuple((b,a) for a,b in e)
    return e,promote


def transpose_distance():
    # Exhaust all first three keys. At tick four conflict depends only on
    # whether the reverse of the query is present in the ordered relation.
    # Weight exact copy-lag probabilities in units of (40*30)^-1 per tick.
    def visit(hist,p,q,weight):
        if len(hist)<3:
            for a,b in EDGES:
                r,y=advance(p,(a,b),True)
                s,z=advance(q,(b,a),True)
                if y!=z:
                    raise AssertionError('premature difference')
                m=40-len(hist)+30*hist.count((a,b))
                visit(hist+((a,b),),r,s,weight*m)
            return
        for a,b in EDGES:
            if bool(p[b]&(1<<a))!=bool(q[a]&(1<<b)):
                count[hist.count((a,b))]+=1
                mass[0]+=weight*(37+30*hist.count((a,b)))
    count=Counter()
    mass=[0]
    visit((),(0,)*6,(0,)*6,1)
    return count,F(mass[0],1200**4)


def sphere_error(m,n):
    """Exact converse for uniform m-ary decisions with n BSC(1/10) uses."""
    slots=1<<n
    correct=0
    for j in range(n+1):
        used=min(slots,m*comb(n,j))
        correct+=used*9**(n-j)
        slots-=used
        if slots==0:
            break
    return j,1-F(correct,m*10**n)


def timing_blocks(count):
    # Emit run lengths of command prefixes. Extra padding is omitted.
    out=[]
    for k in range(16,1,-1):
        for _ in range(count):
            if not out or sum(out[-1])==24:
                out.append([1]*k)
            out[-1][k-1]+=1
    return out


def tail(n,k):
    return F(sum(comb(n,j)*9**(n-j) for j in range(k,n+1)),10**n)


def timing():
    out={}
    pre=[]
    for n,repeats,cut in ((16,12,7),(32,14,14)):
        add=timing_blocks(repeats)
        pre+=add
        counts=[sum(row[j]-1 for row in pre if j<len(row)) for j in range(1,16)]
        if len(pre)!=n-2 or len(set(counts))!=1:
            raise ValueError('bad design')
        r=counts[0]
        out[n]=dict(extra_orders=len(add),copies_per_key=r,threshold=cut,
                    false_promote_max=float(tail(48,24)+tail(r,r-cut+1)),
                    false_protect_max=float(tail(48,24)+15*tail(r,cut)),
                    equal_likelihood_completions_min=factorial(14))
    return out


def main():
    counts,trans=transpose_distance()
    inv=F(8*39,40*30**2)
    tri=F(24*39*38,40**2*30**3)
    out={}
    for p in (False,True):
        m=factorial(30)//factorial(6)//(1 if p else 2)
        distance=min(inv,tri,trans if p else 1)/36
        odds={}
        for k in (16,32):
            n=23*(k-2)
            radius,v=sphere_error(m,n)
            odds[k]=dict(positions=n,residual_shell=radius,
                         exact_failure_min=float(v),population_error_min=float(v*distance/2))
        out['Promote' if p else 'Protect']=dict(behavior_count=m,bits=log2(m),
                distance_min_bound=float(distance),bounds=odds)
    return dict(policies=out,timing=timing(),
                transpose_tick_four=dict(count_by_repetition=dict(counts),
                                          probability=str(trans),decimal=float(trans)),
                anchor_flip_failure_max=float(tail(48,24)))


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,separators=(',',':')))
