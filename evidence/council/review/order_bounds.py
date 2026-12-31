"""Information and mode tests for the arbitration design. No installation records."""
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import comb, factorial, log2
import json
if __package__:
    from . import appeal_probe
else:
    import appeal_probe

N=factorial(24)
RATES=(3,8,15)
GRID=tuple((100-f,m) if flip else (f,100-m)
           for f,m,flip in product(RATES,RATES,(False,True)))


def check(cond):
    if not cond:
        raise ValueError('inconsistent result')


def run(word,beats,appeal):
    leader=old=word[0]
    result=[]
    for c in word[1:]:
        accept=c!=leader and (beats(c,leader) or (appeal and beats(c,old)))
        result.append(int(accept))
        if accept:
            leader=c
        old=c
    return result


def tournament(ranks):
    return lambda i,j:sum(p[i]>p[j] for p in ranks)>len(ranks)//2


def inversion(p):
    return sum(1<<b for b,(i,j) in enumerate(combinations(range(len(p)),2)) if p[i]>p[j])


def orbit(code,n):
    wins=[[False]*n for _ in range(n)]
    for k,(i,j) in enumerate(combinations(range(n),2)):
        wins[i][j]=bool(code>>k&1)
        wins[j][i]=not wins[i][j]
    return {sum(1<<b for b,(i,j) in enumerate(combinations(p,2)) if wins[i][j])
            for p in permutations(range(n))}


def population(n):
    # Normalize the first ranking to increasing order. Majority then
    # reverses precisely the intersection of the other inversion sets.
    ranks={inversion(p) for p in permutations(range(n))}
    bins=Counter(u&v for u,v in product(ranks,repeat=2))
    labelled={}
    for k in bins:
        if k in labelled:
            continue
        copies=orbit(k,n)
        mass=sum(bins[t] for t in copies)*factorial(n)//len(copies)
        for t in copies:
            labelled[t]=mass
    check(sum(labelled.values())==factorial(n)**3)
    return labelled


def exhaustive(n=6):
    counts=population(n)
    total=factorial(n)**3
    labels=set()
    for k in counts:
        order={pair:b for b,pair in enumerate(combinations(range(1,n+1),2))}
        def beats(i,j):
            if i==0 or i==j:
                return False
            if j==0:
                return True
            ix=order[min(i,j),max(i,j)]
            return bool(k>>ix&1)==(i<j)
        for appeal in (False,True):
            code=sum(run(pair[::-1],beats,appeal)[0]<<b for pair,b in order.items())
            flag=run([1,0,2,0,1],beats,appeal)[-1]
            check((code,flag)==(k,appeal))
            labels.add((code,flag))
    transitive=sum(counts[inversion(p)] for p in permutations(range(n)))
    return dict(n=n,ordered_triples=total,relations=len(counts),behaviors=len(labels),
                min_fiber=min(counts.values()),max_fiber=max(counts.values()),
                transitive_count=transitive,transitive_probability=transitive/total,
                transitive_24_upper=(transitive/total)**(24//n))


def probes():
    # Every shorter pattern, up to role names, admits a total order
    # on which the entire answer vector fails to distinguish the policies.
    total=0
    for n in range(2,5):
        rules=[tournament([(0,)+p]) for p in permutations(range(1,n+1))]
        for w in product(range(n+1),repeat=n):
            check(any(run(w,f,True)==run(w,f,False) for f in rules))
            total+=1
    q=appeal_probe.probes()
    check(q[:2]==[[0]*9,[0]+[1]*8])
    for p,mode in product(((0,1,2),(0,2,1)),(False,True)):
        bits=[run(w,tournament([p]),mode) for w in q]
        check(sum(map(sum,bits))==(17 if mode else 3))
        for flip in range(2):
            y=[[d^flip for d in row] for row in bits]
            check(appeal_probe.decide(y)['appeal']==mode)
            check(appeal_probe.short_decision(y[:4])['appeal']==mode)
    history=[[3,1,2],[3,2,2]]
    return dict(shorter_patterns=total,universal=[1,0,2,0,1],
        previous_witness=history,leader=[run(w,int.__gt__,False) for w in history],
        appeal=[run(w,int.__gt__,True) for w in history])


def altered(i,j,n=24):
    # i<j. Move i above j in one ranking, j below i in the other.
    base=list(range(n+1))
    high=base.copy()
    high[i:j+1]=[j]+list(range(i,j))
    low=base.copy()
    low[i:j+1]=list(range(i+1,j+1))+[i]
    return base,high,low


def ambiguity():
    pairs=list(combinations(range(1,25),2))
    for i,j in pairs:
        beats=tournament(altered(i,j))
        check(all(beats(a,b)==((a,b)==(i,j)) for a,b in pairs))
    # Three interleaved pairs of local orders, then free votes on
    # disagreements inside each block.
    support=8*((factorial(8)**2)*factorial(9)//256)**3
    cases={}
    for cap in (6,16,32):
        free=8*(cap-2)
        cases[str(cap)]=dict(replies=free,actions=11*cap,
              unseen_reversals=max(0,276-free),near_error=max(0,276-free)/552)
    return dict(support_lower=support,log2_lower=log2(support),caps=cases)


def automorphisms(n):
    bound=[1,1]
    for k in range(2,n+1):
        best=max(bound[i]*bound[k-i] for i in range(1,k))
        if k%2:
            best=max(best,k*bound[k//2]**2)
        bound.append(best)
    return bound[n]


def target_weight(i):
    # Probability of seeing one fixed current item, with all previous
    # items among a particular set of i other items, at a mean scored step.
    direct=sum(F(i,24)**t for t in range(1,25))
    subset=sum(F(comb(i,k)*comb(23-i,5-k),comb(23,5))*
               sum(F(k,6)**t for t in range(1,25)) for k in range(6))
    return (direct+subset)/(2*24**2)


def volume(scale):
    # Count permutations by the sum of downward-rounded inversion costs.
    weights=list(map(target_weight,range(24)))
    hist=[1]
    for i in range(24):
        costs=[int(scale*(weights[i]-weights[j])) for j in range(i+1)]
        new=[0]*(len(hist)+max(costs))
        for delta in costs:
            for k,c in enumerate(hist):
                new[k+delta]+=c
        hist=new
    check(sum(hist)==N)
    return hist


def channel(n,f,m):
    t=F(min(f,m),100-abs(f-m))
    a,b=t.numerator,t.denominator
    values=[a**i*(b-a)**(n-i) for i in range(n+1)]
    thresholds=[0]
    paid=[0]
    for i,v in enumerate(values):
        count=N*comb(n,i)
        thresholds.append(thresholds[-1]+count)
        paid.append(paid[-1]+count*v)
    denom=N*b**n
    check(paid[-1]==denom)
    def covered(volume):
        slots=volume<<n
        j=bisect_right(thresholds,slots)-1
        if j==n+1:
            return denom
        return paid[j]+values[j]*(slots-thresholds[j])
    return covered,denom


def acquisition(scale=100000):
    hist=volume(scale)
    volumes=[]
    total=0
    for c in hist[:-1]:
        total+=c
        volumes.append(total)
    orbit_bound=automorphisms(24)
    ids={}
    for cap in (6,16,32):
        lines=[]
        for f,m in product(RATES,repeat=2):
            covered,denom=channel((cap-2)*8,f,m)
            lower=F(sum(denom-covered(v) for v in volumes),denom*scale)
            lines.append(dict(Route_exact=F(covered(1),denom),
                          majority_exact=F(covered(orbit_bound),denom),
                          Route_loss=F(100-f-m,100)**2*lower))
        ids[str(cap)]=dict(rate_average={k:float(sum(z[k] for z in lines)/9) for k in lines[0]},
                          symmetric_15={k:float(t) for k,t in lines[-1].items()})
    return dict(group_bound=orbit_bound,scale=scale,caps=ids)


def binomial(n,k,p):
    return comb(n,k)*p**k*(1-p)**(n-k)


def tail(n,k,p=F(15,100)):
    return sum(binomial(n,t,p) for t in range(k,n+1))


def head_bound(n1):
    # Enumerate both paid counts. Round expected loss contributions
    # up at 1e-18 per cell before summing.
    n0=48-n1
    unit=10**18
    loss=[[0,0] for _ in GRID]
    for i,j in product(range(n0+1),range(n1+1)):
        weights=[p**i*(100-p)**(n0-i)*q**j*(100-q)**(n1-j) for p,q in GRID]
        den=sum(weights)
        numerators=[sum(w*head[b] for head,w in zip(GRID,weights)) for b in range(2)]
        div=den**2*100**50
        size=comb(n0,i)*comb(n1,j)
        for row,h,w in zip(loss,GRID,weights):
            for b in range(2):
                t=unit*size*w*(numerators[b]-den*h[b])**2
                row[b]+=(t+div-1)//div
    return F(max(map(max,loss)),unit)


def mode():
    # With the short rule, the early two contain one true yes on Leader,
    # and both are true on Appeal. The late six have common clean label.
    u=F(15,100)
    short_L=tail(16,8)+tail(6,4)+binomial(6,3,u)*u*F(97,100)
    short_A=tail(16,8)+tail(6,4)+binomial(6,3,u)*(1-(1-u)**2)
    report=dict(short_Leader=float(short_L),short_Appeal=float(short_A))
    for name,n1,err in (('Leader',3,tail(14,7)),('Appeal',17,tail(16,8))):
        total=tail(32,16)+err
        calibration=head_bound(n1)
        lower=1-calibration-total*F(94,100)**2
        report[name]=dict(error_upper=float(total),calibration_upper=float(calibration),
                          true_relation_expected_Q_lower=float(lower))
    return report


def main():
    report=dict(ambiguity=ambiguity(),witness=probes(),mode=mode(),reduced=exhaustive(),
                cold=acquisition())
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
