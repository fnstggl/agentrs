"""Finite noisy channel checks for synthetic aliases. No source keys or assessment lines."""
from fractions import Fraction as F
from math import comb,factorial,log2
from itertools import product
import json

from aliases.host import effects,validate,charges
if __package__:
    from .alias_states import states
    from .alias_orbit import stress
    from .alias_expect import majority,KINDS,evaluate
else:
    from alias_states import states
    from alias_orbit import stress
    from alias_expect import majority,KINDS,evaluate

RULE=[list(range(i,i+3)) for i in range(0,12,3)]
EARLY=[0,1,2,3,4,7,12,24,56,192,1536,3584,4094,4095]
ALL=4095


def check(x):
    if not x:
        raise ValueError('alias limit check failed')


def cardinality(n):
    return factorial(3*n)//(2**n*factorial(n))


def converse(n,k=4,laws=1):
    """Grant the decoder one exact k-clause subset, ignoring retrieval costs."""
    size=laws*cardinality(4)
    compatible=cardinality(4-k)
    budget=compatible*2**n
    numerator=0
    for errors in range(n+1):
        shell=size*comb(n,errors)
        used=min(budget,shell)
        numerator+=used*15**(n-errors)
        budget-=used
        if budget==0:
            break
    check(budget==0)
    accuracy=F(numerator,size*16**n)
    return dict(upper=float(accuracy),fraction=[accuracy.numerator,accuracy.denominator],
                final_distance=errors,allowed_per_leaf=compatible)


def questions():
    opening=[[[0]],[[1,1],[1]]]
    sources=[[[1,0,x],[0,1],[1]] for x in EARLY]
    direction=[[1,0,3],[1,1],[0]]
    return opening+sources+[direction]*16


def fixtures():
    # Designed examples, not random test lines. All copies attach.
    lines=[]
    for i in range(64):
        v=i%2
        background=[[2,0],[3,1],[2,1],[2,0],[3,0],[0,1-v]]
        for actor in (0,1):
            lines.append(background+[[1,0,3+8*i],[actor,v],[1-actor]])
    return lines


def report(law,words):
    return [effects((law,RULE,0),w)[1] for w in words]


def paired():
    x=questions()
    for w in x:
        validate(w,5)
    lines=fixtures()
    check(len(lines)==len(set(json.dumps(w) for w in lines))==128)
    s,t=map(lambda law:report(law,x),KINDS)
    a,b=map(lambda law:report(law,lines),KINDS)
    check(s[:16]==t[:16] and s[16:]==[0]*16 and t[16:]==[1]*16)
    check([v!=u for v,u in zip(a,b)]==[False,True]*64)
    # The sufficient statistics are the two independent noise counts.
    errors=0
    total=0
    for sign,truth,n1,n2 in product(range(2),range(2),range(17),range(17)):
        weight=comb(16,n1)*comb(16,n2)*15**(32-n1-n2)
        early=n1 if not sign else 16-n1
        late=n2 if (sign^truth)==0 else 16-n2
        first,second=int(early>8),int(late>8)
        selected=first^second
        mistakes=early+(16-late if selected else late)
        fitted=int(mistakes>16)
        check(fitted==first)
        # First coordinate scores common examples, second scores distinguishing ones.
        errors+=weight*((fitted!=sign)+((fitted^selected)!=(sign^truth)))
        total+=2*weight
    check(F(errors,total)==majority(16))
    loss=majority(16)
    return dict(words=x,early=s[:16],late=[s[16:],t[16:]],early_bill=charges(x[:16]),bill=charges(x),
                fixtures=len(lines),different=sum(u!=v for u,v in zip(a,b)),
                frozen_upper=.75,fresh_accuracy=float(1-loss),fresh_error=[loss.numerator,loss.denominator])


def membership():
    # Exact alternative probes, including a two-context generalization.
    m=[int(any((x>>i)&7==3 for i in range(0,12,3))) for x in range(4096)]
    check(sum(m)==1695 and sum(m[1<<i] for i in range(12))==0)
    words=[[[1,0,t],[0,1],[1]] for t in range(4096)]
    for law in KINDS:
        check(report(law,words)==m)
        check([i for i in range(12) if m[ALL^(1<<i)]]==[2,5,8,11])
        for x,y in product((0,3,7,24,1536),repeat=2):
            def variant(v):
                q=[[1,0,x],[0,1],[2,1,y],[1,v],[2]]
                validate(q,5)
                return effects((law,RULE,0),q)[1]
            check(variant(1)==(m[x]|m[y]))
            check(variant(0)==(m[x]&(1-m[y])))
    by_weight=[sum(m[x] for x in range(4096) if x.bit_count()==w) for w in range(13)]
    check(by_weight[7]*2==comb(12,7))
    return dict(firing=sum(m),active_masks=by_weight,best_fixed_context_errors=sum(
                min(comb(12,w)-v,v) for w,v in enumerate(by_weight)))


def proof():
    eps=1/16
    rate=1+eps*log2(eps)+(1-eps)*log2(1-eps)
    return dict(cardinality=cardinality(4),per_bit=rate,membership=membership(),ambiguity=paired(),
                noisy={str(n+2):dict(known_law={str(k):converse(n,k) for k in range(1,5)},
                                     law_and_rule=converse(n,4,2),information=n*rate)
                       for n in (14,30)},
                fragment_library={str(k):cardinality(4)//cardinality(4-k) for k in range(1,5)},
                states={kind:states(kind) for kind in KINDS},expected=evaluate(),stress=stress())


if __name__=='__main__':
    print(json.dumps(proof(),sort_keys=True,separators=(',',':')))
