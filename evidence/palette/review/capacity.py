"""Prior and information limits using only the mathematical palette model."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product,permutations,combinations
from math import factorial as fact, comb, log2, prod, floor
import json


def check(ok,label):
    if not ok:
        raise ValueError(label)


def roles(flags=8,repeats=3):
    # Count balanced columns with three distinct entries at each key.
    # In each equality inclusion-exclusion term a key is either unrestricted,
    # a two-column match, or a triple match (coefficient +2).
    terms=[]
    scale=fact(repeats)**3
    for x,y,z,h in product(range(repeats+1),repeat=4):
        remaining=[repeats-h-p-q for p,q in [(x,y),(x,z),(y,z)]]
        if min(remaining)<0:
            continue
        weight,rem=divmod(scale,prod(fact(i) for i in (x,y,z,h,*remaining)))
        check(not rem,'integer weight')
        terms.append((x,y,z,h,weight))
    n=flags*repeats
    cells={(0,0,0,0):1}
    for _ in range(flags):
        nxt=Counter()
        for (a,b,c,t),v in cells.items():
            for x,y,z,h,w in terms:
                q=(a+x,b+y,c+z,t+h)
                if sum(q)<=n:
                    nxt[q]+=v*w
        cells=nxt
    total=0
    for (a,b,c,t),v in cells.items():
        free=n-a-b-c-t
        total+=((-1)**(a+b+c)*(1<<t)*v*(fact(n)//fact(free))
                *fact(free+a)*fact(free+b)*fact(free+c))
    result,rem=divmod(total,scale**flags)
    check(not rem,'integer count')
    return result


def local():
    return [(a,b,c,s,t) for a,b,c in permutations(range(8),3) for s,t in product(range(2),repeat=2)]


def reply(rule,x):
    a,b,c,s,t=rule
    return ((x>>b&1)^s) if x>>a&1 else ((x>>c&1)^t)


@lru_cache(maxsize=1)
def tables():
    return [sum(reply(rule,x)<<x for x in range(256)) for rule in local()]


def sphere(weights,length=24):
    out=Counter({0:1})
    for _ in range(length):
        nxt=Counter()
        for i,n in out.items():
            for x,c in weights.items():
                nxt[i+x]+=c*n
        out=nxt
    return out


def active_mass(horizon=24):
    # Unconditional probabilities indexed by depth, retaining only histories
    # that can still display root. A root-level replacement loses it forever.
    p=[Fraction(1)]+[Fraction(0)]*5
    root=Fraction(0)
    for _ in range(horizon):
        q=[Fraction(0)]*6
        for d,mass in enumerate(p):
            q[d]+=mass*Fraction(22+32*(d>0)+24*(d==5),100)
            q[max(d-1,0)]+=mass*Fraction(22,100)
            if d<5:
                q[d+1]+=mass*Fraction(24,100)
        p=q
        root+=p[0]
    return 1-root/horizon


def spectrum():
    signatures=tables()
    check(len(signatures)==len(set(signatures))==1344,'local functions')
    hist=Counter((q^signatures[0]).bit_count() for q in signatures)
    for z in signatures:
        check(z.bit_count()==128 and Counter((q^z).bit_count() for q in signatures)==hist,'sphere')
    return hist


def exponential_bound(hist,base):
    # Local distances are measured in units of 16 disagreements. Given the
    # nearest local function at distance t, each alternative is at distance
    # at least max(t, k-t), k its separation from that nearest rule.
    check(all(i%32==0 for i in hist) and base>1,'finite breakpoints')
    vals={}
    for z in hist:
        t=z//32
        vals[t]=sum(count*base**(-max(t,k//16-t)) for k,count in hist.items())
    return vals


def limits(themes,hist,active,leaves):
    from math import log,exp
    r=Fraction(55,8)
    bound=max(exponential_bound(hist,r).values())
    budget=min(Fraction(1),Fraction(leaves,themes)*bound**24)
    power=384*log(r)/float(active)
    minimum_error=-log(budget)/power
    threshold=Fraction(384,20)/active
    ceiling=-(-threshold.numerator//threshold.denominator)
    # Rational success upper bound, conservatively rounding up the exponent.
    mass=min(1,budget*r**ceiling)
    # Finite-sample bound only for a fresh independent draw of 256 words.
    q=307/6144
    tail=1.
    if minimum_error>q:
        c=(minimum_error-q)/(minimum_error*(1-q))
        # The curvature condition ensures Jensen's inequality applies.
        if c<=power/(power+255):
            tail=exp(-256*(q*log(q/minimum_error)+(1-q)*log((1-q)/(1-minimum_error))))
    return dict(leaves=leaves,exact_success=float(min(1,Fraction(leaves,themes))),
                mean_score_max=1-minimum_error,population_95_max=float(mass),
                one_fresh_panel_95_max=tail)


@lru_cache(maxsize=1)
def constants():
    return roles()*4**24,spectrum(),active_mass()


def fixed_limit(orders,capture=False):
    """Fixed, theme-independent input orders including both openings.

    Returns upper bounds over fresh balanced themes given timing and flip.
    Never condition these results on a realized adaptive design.
    """
    observed=[set() for _ in range(24)]
    for order in orders:
        check(len(order)==8,'order length')
        state=None
        saved=[]
        for action,palette in order:
            check(type(action) is type(palette) is int and 0<=action<=49 and
                  0<=palette<256,'command')
            if action<48:
                if action>=24:
                    check(len(saved)<5,'push')
                    saved.append(state)
                state=(action%24,palette)
            elif action==48:
                check(saved,'pop')
                state=saved.pop()
            if state is not None:
                key,initial=state
                observed[key].add(initial if capture else palette)
    masks=[sum(1<<t for t in entries) for entries in observed]
    counts=[len({table&m for table in tables()}) for m in masks]
    n,h,w=constants()
    leaves=min(n,prod(counts))
    return dict(palettes=[len(a) for a in observed],patterns=counts,
                direct=limits(n,h,w,leaves),any_final_sign=limits(n,h,w,2*leaves))


def probes():
    # Each flag is present in a different two-element subset of the five ticks.
    pairs=list(combinations(range(5),2))[:8]
    return [sum((t in pair)<<i for i,pair in enumerate(pairs)) for t in range(5)]


def four_tick_obstruction():
    from itertools import combinations_with_replacement
    # Complement individual input columns so the first row is zero, then
    # reorder columns. Both operations preserve the multiplexer family.
    count=0
    for columns in combinations_with_replacement(range(8),8):
        def possible():
            for a,X in enumerate(columns):
                left=[i for i,Y in enumerate(columns) if i!=a and (X&Y) in (0,X)]
                right=[i for i,Y in enumerate(columns) if i!=a and not Y&(7-X)]
                if any(i!=j for i in left for j in right):
                    return True
            return False
        check(possible(),'universal variation below five')
        count+=1
    return count


def timing():
    word=probes()
    times=Counter()
    for rule in local():
        responses=[reply(rule,x) for x in word]
        t=next(j for j,x in enumerate(responses,1) if x!=responses[0])
        times[t]+=1
    return dict(palettes=word,first_different=dict(times),four_tick_classes=four_tick_obstruction())


def report():
    n,h,w=constants()
    vol=sphere(h)
    # Population radius .05 implies pairwise distance at most .10.
    cutoff=Fraction(6144,10)/w
    size=sum(count for mistakes,count in vol.items() if mistakes<=cutoff)
    q=exponential_bound(h,Fraction(55,8))
    acceptance=Fraction(roles(),(fact(24)//fact(3)**8)**3)
    ceiling={key:limits(n,h,w,1<<bits) for key,bits in (
        ('16',120),('16_with_late_flip',121),('32',248))}
    return dict(role_matrices=roles(),acceptance=float(acceptance),themes=n,structural_bits=log2(n),
                displayed_behaviors=4*n+16,paired_draws=14*n,active_mass=str(w),
                spectrum=dict(h),min_distance=float(w/48),
                same_theme_mode_gap=float((w-Fraction(56,100))/2),
                powers={t:float(v) for t,v in q.items()},
                diameter_floor=int(cutoff),diameter_volume=size,
                diameter_success_max=float(Fraction(size*(1<<120),n)),
                earliest_exact_orders=1+((n-1).bit_length()+7)//8,
                ceilings=ceiling,timing=timing())


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
