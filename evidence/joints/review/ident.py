"""A priori checks of assembly identifiability and a selective eight-call guard.

No cases, installed simulator, random stream or judge are used.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb
import json

LEVELS=(1,3,5)
GRID=tuple((a,b) for f,m in product(LEVELS,repeat=2)
           for a,b in ((f,20-m),(20-f,m)))
LAWS=('Mesh','Stop')
PINS=range(4)
CHANNELS=range(5)
JOINTS=[8+16*k+4*i+j for i,j in permutations(PINS,2) for k in CHANNELS]
ALL=(1<<16)-1


def check(ok,why):
    if not ok:
        raise ValueError(why)


def worlds():
    yield 'Plain',()
    yield 'Rewire',()
    for name,base in zip(LAWS,(2,4)):
        for parameters in product(range(base),repeat=5):
            yield name,parameters


@lru_cache(None)
def mask(kind,value,i,j):
    total=0
    for bits in range(16):
        x,y=(bits>>i)&1,(bits>>j)&1
        allowed=(x==value if kind=='pin' else
                 (x^y)==value if kind=='Mesh' else 2*x+y!=value)
        if allowed:
            total|=1<<bits
    return total


def token_mask(model,t):
    name,table=model
    if t<8:
        i,b=divmod(t,2)
        if name=='Rewire' and b and i:
            i=1+i%3
        return mask('pin',b,i,i)
    if name not in LAWS:
        return ALL
    k,code=divmod(t-8,16)
    return mask(name,table[k],*divmod(code,4))


def clean(model,word):
    active=ALL
    for t in word:
        active&=token_mask(model,t)
    return int(bool(active))


def bill(words):
    check(all(type(w) is list and len(w)<=6 and all(type(t) is int and
              (0<=t<8 or t in JOINTS) for t in w) for w in words),'legal word')
    n=len(words)
    m=sum(map(len,words))
    return dict(resets=n,requests=n,tokens=m,fields=2*m+sum(t>=8 for w in words for t in w),
                actions=m+2*n)


def universal(k=0):
    return [0,5,9+16*k,17+16*k]


def split(k,b=0,column=False):
    joints=(12,16) if column else (9,10)
    return [b,2,5]+[c+16*k for c in joints]


def parity(k):
    return [0,2,9+16*k]


def ideal(ask):
    """Optimal worst-case identification in the noiseless relaxation only."""
    words=[]
    def buy(w):
        words.append(w)
        return ask(w)
    flip=1-buy([])
    check((buy([0,1])^flip)==0,'clean calibration failed')
    def hit(w):
        return buy(w)^flip
    a,b=hit(split(0,0)),hit(split(0,1))
    if a==b==1:
        model=('Plain' if hit([3,4]) else 'Rewire',())
    elif a==b==0:
        model=('Mesh',tuple(1-hit(parity(k)) for k in CHANNELS))
    else:
        model=('Stop',tuple(2*(hit(split(k)) if k else a)+hit(split(k,column=True))
                            for k in CHANNELS))
    return model,flip,bill(words)


def audit_clean():
    counts=Counter()
    meters={}
    for model in worlds():
        name,p=model
        check(clean(model,universal())==int(name!='Mesh'),'universal')
        if name=='Stop':
            check(all(clean(model,split(k,0,c))==(p[k]%2 if c else p[k]//2)
                      for k in CHANNELS for c in (False,True)),'bit test')
        for flip in range(2):
            decoded,sign,meter=ideal(lambda w:clean(model,w)^flip)
            check(decoded==model and flip==sign,'clean recovery')
            check(meter['requests']<=13,'clean bound')
            meters[name]=meter
        counts[name]+=1
    # Three-token words cannot universally separate the two changed laws.
    # It suffices to find at least one pair of changed worlds with the same
    # output, for every such word. Use only homogeneous catalog alternatives.
    examples=[(law,(code,)*5) for law,radix in zip(LAWS,(2,4)) for code in range(radix)]
    # Idempotent conjunction and homogeneous catalogs allow collapsing
    # repeated tokens, order and catalog indices for this obstruction.
    tokens=list(range(8))+JOINTS[::5]
    examined=0
    for length in range(4):
        for word in combinations(tokens,length):
            yes={clean(m,word) for m in examples[:2]}
            no={clean(m,word) for m in examples[2:]}
            check(yes&no,'short separator')
            examined+=1
    return dict(worlds=counts,cost=meters,short_words=examined)


def guard_next(y):
    """Return the next paid word, without seeing the offered donor or the rates."""
    n=len(y)
    check(n<8 and all(type(i) is int and i in (0,1) for i in y),'prefix')
    if n<2:
        return [[],[0,1]][n]
    # If anchors disagree after correction, the guard cannot accept.
    if y[0]==y[1]:
        return parity(n-2) if n<7 else split(0)
    if n==2:
        return []
    if y[2]!=y[0]:
        return parity(n-3)
    if n<7:
        return universal()
    votes=y[3:7].count(y[0])
    if votes in (1,3):
        return universal()
    return split(0) if votes==4 else parity(0)


def guard_decision(y):
    check(len(y)==8 and all(type(i) is int and i in (0,1) for i in y),'eight prices')
    if y[0]==y[1] or y[2]!=y[0]:
        return None
    a=y[3:7].count(y[0])
    if a in (0,4):
        return LAWS[a//4]
    if a==2:
        return None
    if a==3 and y[7]==y[0]:
        return 'Stop'
    if a==1 and y[7]!=y[0]:
        return 'Mesh'
    return None


def guard(ask):
    x,y=[],[]
    for _ in range(8):
        x.append(guard_next(y))
        y.append(ask(x[-1].copy()))
    return dict(x=x,y=y,call=guard_decision(y),bill=bill(x))


def audit_guard():
    # Every decision agrees pathwise with the non-stopping 3+5 rule,
    # ignoring all replies after the latter is already determined.
    max_cost=Counter()
    tally=Counter()
    for row in product((0,1),repeat=8):
        it=iter(row)
        record=guard(lambda w:next(it))
        votes=row[3:].count(row[0])
        right=(row[0]==row[2] and row[0]!=row[1])
        call=('Stop' if votes>=4 else 'Mesh' if votes<=1 else None) if right else None
        check(call==record['call'],'stopping')
        max_cost|=Counter(record['bill'])
        tally[str(call)]+=1
    # Exact independent errors on three orientation anchors and five
    # universal probes. No distribution over catalog entries is assumed.
    cases=[]
    for law,f,m in product(LAWS,LEVELS,LEVELS):
        e=F(f if law=='Mesh' else m,20)
        a,b=F(f,20),F(m,20)
        good=(1-a)*(1-b)**2
        bad=a*b*b
        fit=(1-e)**5+5*e*(1-e)**4
        wrong=e**5+5*e**4*(1-e)
        correct,misled=good*fit+bad*wrong,bad*fit+good*wrong
        check(misled<F(1,50),'two points')
        cases.append(dict(law=law,false_alarm=f,miss=m,correct=float(correct),
                          wrong=float(misled),abstain=float(1-correct-misled)))
    return dict(paths=tally,max_bill=max_cost,cases=cases,
                max_wrong=max(c['wrong'] for c in cases),
                min_correct=min(c['correct'] for c in cases))


def top(t,n,e):
    """Piecewise-linear sum of the largest 2**t/n BSC sequence masses."""
    slots=F(2**t,n)
    total=F(0)
    for j in range(t+1):
        size=min(slots,comb(t,j))
        total+=size*(1-e)**(t-j)*e**j
        slots-=size
    return total


def ceilings(n):
    result={}
    for name,count in [('pair',2),('Mesh',32),('Stop',1024)]:
        bound={r:top(n-2,count,F(r,20)) for r in LEVELS}
        average=sum(bound[min(f,m)] for f,m in product(LEVELS,repeat=2))/9
        result[name]=dict(by_min_error={str(k):float(v) for k,v in bound.items()},
                          independent_rates=float(average))
    return result


def calibration(n,feasible):
    """Optimal expected squared calibration error with true structure given."""
    @lru_cache(None)
    def visit(a,i,b,j):
        if a+b<n:
            zero=visit(a+1,i,b,j)+visit(a+1,i+1,b,j)
            one=visit(a,i,b+1,j)+visit(a,i,b+1,j+1)
            return min(zero,one)
        mass=[x**i*(20-x)**(a-i)*y**j*(20-y)**(b-j) for x,y in GRID]
        s=sum(mass)
        score=0.
        for z,freq in enumerate([1.-feasible,feasible]):
            mean=sum(v[z]*p for v,p in zip(GRID,mass))
            second=sum(v[z]**2*p for v,p in zip(GRID,mass))
            score+=freq*((second*s-mean*mean)/s)
        return score
    scale=18*20**(n+2)
    optimum=sum(visit(1,i,1,j) for i,j in product((0,1),repeat=2))/scale
    half=n//2
    static=sum(comb(half,i)*comb(n-half,j)*visit(half,i,n-half,j)
               for i in range(half+1) for j in range(n-half+1))/scale
    visit.cache_clear()
    check(0<optimum<=static+1.e-14,'calibration optimum')
    return dict(best=optimum,balanced=static)


def pair_law(first,second):
    """Exact raw independent-design distribution of the two clean bits."""
    joint=Counter((token_mask(first,t),token_mask(second,t)) for t in JOINTS)
    by_length={d:Counter() for d in range(3,11)}
    for c in range(3):
        active=Counter()
        for indices in combinations(PINS,c):
            for flags in product((0,1),repeat=c):
                a=b=ALL
                for x,y in zip(indices,flags):
                    a&=token_mask(first,2*x+y)
                    b&=token_mask(second,2*x+y)
                active[a,b]+=1
        for d in range(c+1,11):
            after=Counter()
            for (a,b),v in active.items():
                for (u,w),copies in joint.items():
                    after[a&u,b&w]+=v*copies
            active=after
            if d>=3:
                counts=Counter()
                for (a,b),v in active.items():
                    counts[2*int(a!=0)+int(b!=0)]+=v
                size=comb(4,c)*2**c*60**(d-c)
                check(sum(counts.values())==size,'design count')
                for j in range(4):
                    by_length[d][j]+=F(counts[j],3*size)
    return by_length


def frozen_floor(masses):
    # Minimize average squared residual under separate least-squares
    # readouts of a single arbitrary bit on the same word in both worlds.
    def loss(mask):
        risk=F(0)
        for c in range(2):
            group=[j for j in range(4) if (mask>>j&1)==c]
            size=sum(masses[j] for j in group)
            if size:
                for k in range(2):
                    yes=sum(masses[j] for j in group if (j>>k)&1)
                    risk+=yes*(size-yes)/size/2
        return risk
    return min(loss(bits) for bits in range(8))


def obstruction(first,second):
    raw=pair_law(first,second)
    result={}
    for label,lengths in [('short',range(3,7)),('long',range(7,11)),('both',range(3,11))]:
        p=[sum(raw[i][j] for i in lengths)/len(lengths) for j in range(4)]
        check(sum(p)==1,'total mass')
        delta=p[1]+p[2]
        floor=frozen_floor(p)
        result[label]=dict(probabilities=list(map(float,p)),disagreement=float(delta),
            # A free common prediction or a common bit with truth-specific heads.
            common={e:float(delta*F(20-2*e,20)**2/4) for e in LEVELS},
            bit={e:float(floor*F(20-2*e,20)**2) for e in LEVELS})
    return dict(pair=[first,second],**result)


def run():
    mesh=obstruction(('Mesh',(0,0,0,0,1)),('Mesh',(1,0,0,0,0)))
    cross=obstruction(('Mesh',(1,1,0,0,0)),('Stop',(0,)*5))
    check(mesh['both']['bit'][5]>.02 and cross['both']['common'][5]>.03,'obstruction')
    budgets={}
    for n in (8,16,32):
        data=ceilings(n)
        budgets[n]=dict(exact_upper=data,pair_test_error={e:float(1-top(n-2,2,F(e,20))) for e in LEVELS},
                        calibration_endpoint=calibration(n,1.),
                        calibration_half=calibration(n,.5))
    return dict(clean=audit_clean(),guard=audit_guard(),mesh=mesh,cross=cross,budgets=budgets)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':'),allow_nan=False))
