"""Analytic checks on short commissioning, independent of logger data and solvers."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb, log2
import json
if __package__:
    from . import filter_policy as policy
else:
    import filter_policy as policy

N=comb(120,16)
LEVELS=(2,5,10)
PRICES=tuple(product(LEVELS,repeat=2))
PAIRS=policy.PAIRS
SCALE=sum(F(100-f-m,100)**2 for f,m in PRICES)/len(PRICES)


def signal(graph,w,posted):
    r=0
    out=[]
    for x in w:
        event=int(any((x^r)&e==e for e in graph))
        out.append(event)
        if event or not posted:
            r=x
    return out


def lowbit(e):
    return e&-e


def mode_word(e):
    return [lowbit(e),e^lowbit(e)]*4


def scan(edges):
    declared=policy.ordered(edges)
    traces=[]
    for i in (0,8):
        v=0
        w=[]
        for e in declared[i:i+8]:
            v^=e
            w.append(v)
        traces.append(w)
    return traces+[mode_word(declared[0])]


def partition():
    cells=[]
    for a,b in combinations(range(1,16),2):
        if a^b>b:
            cells.append(tuple(1<<(i-1) for i in (a,b,a^b)))
    cells.extend((1<<i,32768) for i in range(15))
    require(sorted(a+b for c in cells for a,b in combinations(c,2))==sorted(PAIRS))
    return cells


def require(ok):
    if not ok:
        raise ValueError('consistency')


def decode(ask,adjacent_known=False):
    # Noiseless reference strategy. No retries or use as a noisy estimator.
    calls=0
    def request(x):
        nonlocal calls
        calls+=1
        require(len(x)==8)
        return ask(x)
    def screen(sets):
        width=8 if adjacent_known else 4
        out=[]
        for i in range(0,len(sets),width):
            chunk=sets[i:i+width]
            x=[]
            if adjacent_known:
                r=0
                for v in chunk:
                    r^=v
                    x.append(r)
            else:
                x=[t for v in chunk for t in (v,0)]
            y=request(x+[0]*(8-len(x)))
            if not adjacent_known:
                require(y[::2]==y[1::2])
                y=y[::2]
            out.extend([b^flip for b in y[:len(chunk)]])
        return out
    flip=request([0]*8)[0]
    require(request([65535,0]*4)==[1-flip]*8)
    cells=partition()
    yes=screen(list(map(sum,cells)))
    known=[sum(c) for c,t in zip(cells,yes) if t and len(c)==2]
    inspect=[a+b for c,t in zip(cells,yes) if t and len(c)==3 for a,b in combinations(c,2)]
    require(len(inspect)<=48)
    known.extend(e for e,b in zip(inspect,screen(inspect)) if b)
    require(len(known) in (1,16))
    posted=False if adjacent_known else request(mode_word(known[0]))[1]==flip
    return sorted(known),posted,flip,calls


def reduced():
    # All 5-channel, three-edge graphs. Check the complete length-two
    # design space as well as every offered three-edge candidate.
    graphs=list(combinations([e for e in PAIRS if e<32],3))
    one=set()
    two=set()
    total=0
    for edges,posted in product(graphs,(False,True)):
        one.add(bytes(signal(edges,[w],posted)[0] for w in range(32)))
        two.add(bytes(z for w in product(range(32),repeat=2)
                      for z in signal(edges,w,posted)))
        for candidate in graphs:
            cursor=0
            w=[]
            for e in candidate:
                cursor^=e
                w.append(cursor)
            require(all(signal(edges,w,posted))==(edges==candidate))
            response=signal(edges,[v for e in candidate for v in (e,0)],posted)
            require(response==[int(e in edges) for e in candidate for _ in range(2)])
            total+=1
    require(len(one)==120 and len(two)==240)
    return dict(graphs=len(graphs),one_frame=len(one),two_frame=len(two),
                verifier_crosses=total)


def mix():
    toggle=Counter({k:F(1,4) for k in range(2,6)})
    sparse=Counter()
    for i,j in product(range(2,6),repeat=2):
        for t in range(min(i,j)+1):
            sparse[i+j-2*t]+=F(comb(i,t)*comb(16-i,j-t),16*comb(16,j))
    return {j:F(25,48)*toggle[j]+F(23,48)*sparse[j] for j in range(11)}


def mismatches():
    near=far=F()
    for k,w in mix().items():
        h=comb(k,2)
        q=F(comb(120-h,16),N)
        near+=w*2*q*h/104
        far+=w*2*q*(1-q)
    return {name:dict(clean=float(p),true_rates_loss=float(SCALE*p))
            for name,p in [('near',near),('far',far)]}


@cache
def ball(d):
    return sum(comb(16,i)*comb(104,i) for i in range(d+1))


@cache
def success(n,t,d):
    # Counts of most probable noise strings over the entire uniform family.
    a,b=t.numerator,t.denominator
    left=ball(d)<<n
    if left >= N<<n:
        return F(1)
    result=0
    for h in range(n+1):
        take=min(left,N*comb(n,h))
        result+=take*a**h*(b-a)**(n-h)
        left-=take
        if left==0:
            break
    return F(result,N*b**n)


def choose(a,b):
    return comb(a,b) if 0<=b<=a else 0


@cache
def extension(k):
    # Number b of other vertices adjacent to either endpoint of a fixed
    # missing pair and number u of graph edges incident to those endpoints.
    counts=Counter()
    for b in range(15):
        for u in range(b,min(2*b,16)+1):
            mass=comb(14,b)*comb(b,u-b)*2**(2*b-u)*comb(91,16-u)
            free=choose(14-b,k-2)-(16-u)*choose(12-b,k-4)
            counts[F(max(free,0),comb(14,k-2))]+=mass
    require(sum(counts.values())==comb(119,16))
    return counts


def loss(k,D):
    if k<2:
        return F()
    counts=extension(k)
    # Lower envelope when all erroneous edges can be chosen on the least
    # observable nonedges. The threshold maximizes the valid affine bound.
    remaining=D
    result=F()
    for q,n in sorted(counts.items()):
        used=min(remaining,F(104*n,comb(119,16)))
        result+=q*used
        remaining-=used
        if not remaining:
            break
    return result/120


def cap(n,f,m):
    t=F(min(f,m),100-abs(f-m))
    bounds=[success(n,t,d) for d in range(16)]
    D=16-sum(bounds)
    factor=F(100-f-m,100)**2
    walk=sum(v*loss(k,D) for k,v in mix().items())
    first=sum(loss(k,D) for k in range(2,6))/96
    return dict(exact=float(bounds[0]),one_swap_or_better=float(bounds[1]),
                mean_missing=float(D),Adjacent_loss=float(factor*walk),
                Posted_loss=float(factor*first))


def caps():
    report={}
    for budget in (6,16,32):
        n=(budget-2)*8
        rows=[cap(n,f,m) for f,m in PRICES]
        report[str(budget)]=dict(bits=n,actions=26*budget,noiseless=float(success(n,F(0),0)),
           symmetric_10=rows[-1],rate_average={k:sum(x[k] for x in rows)/9 for k in rows[0]})
    return report


def bern(n,p,t):
    return comb(n,t)*p**t*(1-p)**(n-t)


def tail(n,p,t):
    return sum(bern(n,p,i) for i in range(max(0,t),n+1))


def guard_prices():
    # Conservative envelope for the orientation tie, true miss and false
    # acceptance. At the complement, a tie is always a sign error.
    p=F(1,10)
    sign=tail(16,p,8)
    reject=tail(24,p,10)
    vote=tail(7,p,4)
    far=sum(F(comb(12,j)*comb(108,16-j),N)*sum(
        bern(2*j,F(98,100),z)*tail(24-2*j,p,15-z) for z in range(2*j+1))
        for j in range(13))
    # A uniform one-swap may leave every tested edge. Even if it removes
    # one, the remaining 22 true votes suffice with high probability.
    accepts_near=F(1,4)*(1-reject)+F(3,4)*tail(22,1-p,15)-sign
    return dict(sign=float(sign),match_reject=float(sign+reject),
                far_accept=float(sign+far),mode_error_given_match=float(sign+vote),
                any_match_error=float(sign+vote+reject),near_accept_lower=float(accepts_near))


def disclosure():
    # A uniform true packet. The first twelve order statistics are exposed.
    mass={r:F(comb(r-1,11)*comb(120-r,4),N) for r in range(12,117)}
    require(sum(mass.values())==1)
    remaining=sum(p*log2(comb(120-r,4)) for r,p in mass.items())
    return dict(explicit_edges=12,mean_residual_bits=remaining,
        mutual_information_bits=log2(N)-remaining,
        exact_guess=float(sum(p/comb(120-r,4) for r,p in mass.items())),
        mean_missing=float(sum(p*(4-F(16,120-r)) for r,p in mass.items())))


def witness():
    # Two disjoint cliques of orders four and five, remaining slots unused.
    left,right=tuple(1<<j for j in range(4)),tuple(1<<j for j in range(4,9))
    H=[a+b for c in (left,right) for a,b in combinations(c,2)]
    cross=[a+b for a,b in product(left,right)]
    require(len(H)==16 and len(cross)==20)
    max_changed=0
    for w in range(512):
        pos={e for e in H if w&e==e}
        extra=sum(w&e==e for e in cross)
        # Number of the 320 alternatives giving a different answer.
        diff=16*extra if not pos else 20-extra if len(pos)==1 else 0
        max_changed=max(max_changed,diff)
    require(max_changed==20)
    # With f=m=.10 the one-sided likelihood multipliers are 9 and
    # 1/9. Secant through integer exponents -2 and -1, with truncation.
    risk=F(1,2)*(1+8*(2-F(4,5)*32/16))/81
    # Exact clean target separation over every replacement in the family.
    values=[]
    for e,f in product(H,cross):
        measure=F()
        for w in range(512):
            if bool(any(w&z==z for z in H))==bool(any(w&z==z for z in H if z!=e) or w&f==f):
                continue
            measure+=payment(w.bit_count())
        values.append(measure)
    return dict(graph=H,cross=cross,max_distinguished=max_changed,
        conditional_bayes_error=float(risk),uniform_near_bayes_error=float(risk*20/104),
        separation=[float(min(values)),float(max(values))],
        conditional_Q_loss_floor=float(F(16,25)*min(values)*risk/2))


@cache
def payment(live):
    return sum(F(choose(7,k-live),comb(16,k))*w for k,w in mix().items())


def main():
    report=dict(graphs=N,reduced=reduced(),construction=dict(cells=len(partition()),
          traces_adjacent_known=15,traces_all=28),acquisition=caps(),
          robust=guard_prices(),disclosure=disclosure(),near_witness=witness(),Adjacent=mismatches())
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
