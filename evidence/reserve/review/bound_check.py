"""Independent fixed-order certificates. Only public finite laws are used."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
from math import comb,perm,factorial
from fractions import Fraction
import json
import subprocess
from pathlib import Path
from sys import argv

Q=Fraction
PREC=54
UNIT=1<<PREC


@lru_cache(None)
def lg(n):
    """Floor of 2^PREC log2(n), by enclosing normalized dyadic squares."""
    k=n.bit_length()-1
    assert n>0 and k<240
    t=1<<256
    lo=hi=(n*t)>>k
    bits=k
    for _ in range(PREC):
        lo,hi=(lo*lo)//t,(hi*hi+t-1)//t
        bits*=2
        if lo>=2*t:
            bits+=1
            lo,hi=lo//2,(hi+1)//2
        assert t<=lo<=hi<=2*t
    return bits


def entropy(mass):
    den=sum(mass)
    total=den*lg(den)-sum(v*lg(v) for v in mass if v)
    return total//den-1,(total+den-1)//den+1


@lru_cache(None)
def forests(n,j):
    """Unordered trees on n named points, j components."""
    if j==0:
        return int(n==0)
    return sum(comb(n-1,a-1)*(1 if a<=2 else a**(a-2))*forests(n-a,j-1)
               for a in range(1,n-j+2))


@lru_cache(None)
def rank(d,k):
    # d distinct uniform simple edges, k marked with a second copy.
    # Count a graph together with j distinguished free components and
    # then invert the upper triangular system of binomial moments.
    mass=[0]*11
    for j in reversed(range(11)):
        count=0
        for n in range(j,min(d+j,10)+1):
            left=d-(n-j)
            count+=comb(10,n)*forests(n,j)*comb(comb(10-n,2),left)*comb(left,k)
        mass[j]=count-sum(comb(i,j)*mass[i] for i in range(j+1,11))
    assert min(mass)>=0 and sum(mass)==comb(45,d)*comb(d,k)
    return mass[::-1]


@lru_cache(None)
def price(d,k,fresh):
    before=rank(d,k)
    after=rank(d+fresh,k+1-fresh)
    scale=sum(before)*sum(after)
    gain=cost=0
    for a,b in zip(before,after):
        n=a*sum(after)
        gain+=n-b*sum(before)
        assert 0<=gain<=n
        if n:
            cost+=n*entropy((gain,n-gain))[1]
    return -(-cost//scale)


def profiles():
    seen=[]
    def branch(word,d,k,bound):
        if len(word)==14:
            seen.append((bound,word))
            return
        branch(word+'n',d+1,k,bound+price(d,k,1))
        if d>k:
            branch(word+'r',d,k+1,bound+price(d,k,0))
    branch('',0,0,0)
    return sorted(seen,reverse=True)


@lru_cache(None)
def successors(fill,sat,parts):
    # Name vertices of a canonical prefix graph. Inside each free component
    # choose a star as representative of its already consumed tree edges.
    owner=[-1]*sat
    used=set()
    for i,q in enumerate(parts):
        start=len(owner)
        owner.extend([i]*q)
        used.update((start,j) for j in range(start+1,start+q))
    assert len(owner)==10
    out=Counter()
    unavailable=len(used)
    for x,y in combinations(range(10),2):
        if (x,y) in used:
            continue
        i,j=owner[x],owner[y]
        if (i==j and (not fill or i==-1)):
            unavailable+=1
            continue
        rest=[v for h,v in enumerate(parts) if h!=i and h!=j]
        if i==-1 or i==j:
            out[sat+parts[j],tuple(rest)]+=1
        else:
            out[sat,tuple(sorted(rest+[parts[i]+parts[j]]))]+=1
    assert sum(out.values())+unavailable==45
    return unavailable,out


@lru_cache(None)
def tails(fill,sat,parts,consumed,length):
    # Split an arbitrary distinct-label suffix at the first admission.
    # The placements of the initial run of refusals are a falling factorial.
    if not length:
        return {0:1}
    blocked,options=successors(fill,sat,parts)
    unused=blocked-consumed
    assert unused>=0
    out=Counter()
    if unused>=length:
        out[0]=perm(unused,length)
    for run in range(min(unused,length-1)+1):
        factor=perm(unused,run)
        for (s,t),m in options.items():
            tail=tails(fill,s,t,consumed+run+1,length-run-1)
            for bits,w in tail.items():
                out[(1+2*bits)<<run]+=factor*m*w
    assert sum(out.values())==perm(45-consumed,length)
    return out


def doubled(k):
    if k==0:
        yield 0,0,1
        return
    for prefix,s,count in doubled(k-1):
        mult=Counter()
        for i,j in combinations(range(10),2):
            mult[(i>=s)+(j>=s)]+=1
        mult[0]-=k-1
        for gain,ways in mult.items():
            if ways:
                yield prefix*4+((1<<gain)-1),s+gain,count*ways


def complete(k,fill):
    values=[]
    for word,s,weight in doubled(k):
        tail=tails(fill,s,(1,)*(10-s),k,14-2*k)
        values.extend(w*weight for w in tail.values())
    assert sum(values)==perm(45,14-k)
    lower,upper=entropy(values)
    return len(values),lower,upper


def counts(binary,n,m):
    return json.loads(subprocess.check_output([str(binary.resolve()),str(n),str(m)]))


def prefix_mass():
    # For one specified unordered pair, stop as soon as both have
    # repeated. Before then, no third role may have appeared.
    return sum((j-1)*(Q(1,24**j)+Q(42,24*23*7**j)) for j in range(4,25))


def classification(binary):
    raw=[counts(binary,n,24) for n in (8,9,10)]
    t=sum(sum(x['three'])*comb(10,x['n']) for x in raw)
    degree=[sum(x['two'][k]*comb(10,x['n']) for x in raw if k<len(x['two']))
            for k in range(11)]
    b=sum(degree)
    den=comb(45,24)
    strict=[0]*4
    leaves={}
    ambiguous=Q(0)
    for v in range(7,10):
        for k in range(1,11-v):
            e=24-2*k
            if e>comb(v,2):
                continue
            core=sum(counts(binary,v,e)['three'])
            count=comb(10,v)*comb(10-v,k)*core*comb(v,2)**k
            strict[k]+=count
            # On the specified support families sum over disjoint pairs
            # of initial letters, weighting by their conditional Bayes risk.
            incidence=Q(4*e*(v-2),v*(v-1))
            ambiguous+=count*(k*incidence+Q(4*comb(k,2),v))
        if comb(v,2)>=23:
            core=sum(counts(binary,v,23)['three'])
            leaves[v]=comb(10,v)*core*(v*(10-v)+comb(10-v,2))
            ambiguous+=leaves[v]*Q(23*4,2*v+(v==8))
    assert t+sum(strict)<=b and b+sum(leaves.values())<=den
    original=(t+Q(b-t,2)+Q(den-b,8))/den
    tightened=(t+Q(degree[0]-t,2)+sum(Q(k,2**j) for j,k in enumerate(degree) if j)
               +Q(den-b-sum(leaves.values()),8)+Q(2*leaves[8],17)+Q(leaves[9],9))/den
    rare_prefix=(Q(1,24**5)+Q(perm(7,3),perm(24,3)*7**5))/2
    order=lg(perm(45,24))-lg(factorial(10))-1
    rare=comb(10,4)+comb(10,5)//2*25
    def lower(saved,controls,limit):
        # saved is a sum of counts multiplied by upper bounds on log class size.
        return order-((saved+(den-controls)*(lg(limit)+1)+den-1)//den)
    one=lower(rare*(lg(10**7)+1),t+rare,3000000)
    two=lower(rare*(lg(10**7)+1),t+rare,900000)
    saved=sum(k*v*UNIT for k,v in enumerate(strict))+sum(leaves.values())*(lg(9)+1)
    main=lower(saved,t+sum(strict)+sum(leaves.values()),10**7)
    result=dict(supports=den,connected3=t,connected2=b,degree_two_histogram=degree,
                attached_pairs=strict[1:],bridges=leaves,
                exact_transfer_limit=float(original),improved_limit=float(tightened),
                bit_error_floor=float((1-tightened)*rare_prefix/24),
                ambiguous_pairs=float(ambiguous/den),pair_stop=float(prefix_mass()),
                adjacency_error_floor=float(ambiguous*prefix_mass()/(den*24)),
                reserve_one_triangle=one/UNIT,reserve_two_triangles=two/UNIT,
                reserve_core=main/UNIT,fill=order/UNIT,raw=raw)
    return result,main,order


def fano(lower,upper,used):
    gap=lower-used*upper
    width=1000000
    left,right=0,width//2
    while right>left+1:
        mid=(left+right)//2
        if entropy((mid,width-mid))[1]*width+101*mid*UNIT<gap*width:
            left=mid
        else:
            right=mid
    return dict(gap=gap/UNIT,exact_error_lower=left/width)


def audit(binary,folder):
    original=json.loads((folder/'probe_bound.json').read_bytes())
    ordered,R,F=classification(binary)
    assert ordered['connected3']==original['graph']['three']
    assert ordered['connected2']==original['graph']['biconnected']
    assert ordered['exact_transfer_limit']==original['graph']['donor_only_limit']
    assert ordered['reserve_two_triangles']>=original['reserve']['fixed']['min_behavior_bits']
    reservation=complete(0,False)
    fillings=[complete(k,True) for k in range(8)]
    for old,(n,lo,hi) in zip([original['reserve'],*original['fill']['leading_doubles']],
                             [reservation,*fillings],strict=True):
        assert n==old['outputs'] and old['bits'][0]<=lo/UNIT<=hi/UNIT<=old['bits'][1]
    choices=profiles()
    selected=[w for u,w in choices if u>=fillings[4][1]]
    assert len(choices)==3432 and set(selected)==set(original['fill']['contenders'])
    assert fillings[4][1]>fillings[5][2]
    r,f=reservation[2],fillings[0][2]
    assert R>15*r and F>22*f
    readable=lambda row:[row[0],row[1]/UNIT,row[2]/UNIT]
    return dict(graph=ordered,reserve_entropy=readable(reservation),
                fill_entropy=[readable(row) for row in fillings],profiles=len(choices),
                candidates=selected,other_upper=choices[4][0]/UNIT,
                reserve16=fano(R,r,14),reserve17=fano(R,r,15),fill_distinct16=fano(F,f,14),
                fixed_minimum=[2-(-R//r),2-(-F//f),2-(-F//fillings[4][2])])


def tests(binary):
    # Directly try every small graph and every one- and two-vertex cut.
    for n in range(4,7):
        pairs=list(combinations(range(n),2))
        for e in range(len(pairs)+1):
            exact=counts(binary,n,e)
            actual={k:[0]*(n+1) for k in ('two','three')}
            for support in combinations(pairs,e):
                neighbors=[set() for _ in range(n)]
                for i,j in support:
                    neighbors[i].add(j)
                    neighbors[j].add(i)
                def joined(without):
                    left=set(range(n))-set(without)
                    queue=[left.pop()]
                    for i in queue:
                        new=neighbors[i]&left
                        queue.extend(new)
                        left.difference_update(new)
                    return not left
                k=sum(len(a)==2 for a in neighbors)
                for name,r in (('two',1),('three',2)):
                    if all(joined(c) for c in combinations(range(n),r)):
                        actual[name][k]+=1
            for name in actual:
                assert actual[name]==exact[name]
    # Direct matching by attainable sets, including duplicated job classes.
    for d in range(4):
        for k in range(d+1):
            bins=[0]*11
            for graph in combinations(combinations(range(10),2),d):
                for marked in combinations(graph,k):
                    masks={0}
                    for edge in graph+marked:
                        masks.update({state|(1<<v) for state in masks for v in edge})
                    bins[max(z.bit_count() for z in masks)]+=1
            assert bins==rank(d,k)
    # Check the stopping-word count and fourth admission criterion.
    for length in range(4,11):
        stops=0
        for word in product((0,1),repeat=length):
            if min(word.count(j) for j in (0,1))<2 or word.count(word[-1])!=2:
                continue
            stops+=1
            for touches in (False,True):
                choices=[(0,1),(int(not touches)+1,3)]
                seats={0}
                for t in word:
                    result={state|(1<<j) for state in seats for j in choices[t]
                            if not (state>>j&1)}
                    seats=result or seats
                assert bool(result)!=touches
        assert stops==2*(length-1)
    print('Checked small labeled graphs, rank distributions and two-label masks.')


if __name__=='__main__':
    binary=Path(argv[1])
    if '--test' in argv:
        tests(binary)
        raise SystemExit
    source=Path(argv[2]) if len(argv)>2 else Path('reserve/review')
    print(json.dumps(audit(binary,source),sort_keys=True,separators=(',',':')))
