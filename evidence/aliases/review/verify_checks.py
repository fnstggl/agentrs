"""Regenerate the preflight goals, diagnostics and bounds independently."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
import json
import sys

from lab.aliases import build

if __package__:
    from . import reference as r
else:
    import reference as r

check=r.check
OPEN=[[[0]],[[1,1],[1]]]


def source(g,k):
    rng=Random(g)
    order=list(range(12))
    for i in range(11,0,-1):
        j=rng.randrange(i+1)
        order[i],order[j]=order[j],order[i]
    orientation=rng.getrandbits(1)
    return k,[order[j:j+3] for j in range(0,12,3)],{'Keep':0,'Flip':1}.get(k,orientation)


def goals(g):
    rng=Random(790000+g)
    def copy():
        a=rng.randrange(4)
        q=rng.randrange(3)
        return [a,3 if q==a else q,rng.randrange(4096)]
    def operation():
        return copy() if rng.getrandbits(1) else [rng.randrange(4),rng.getrandbits(1)]
    words=[]
    for j in range(128):
        size=6+rng.randrange(5)
        line=[operation() for _ in range(size)]
        if j<42:
            line.extend([operation(),operation(),[rng.randrange(4)]])
        else:
            d,s,x=copy()
            write,read=(s,d) if j%2 else (d,s)
            line.extend([[d,s,x],[write,rng.getrandbits(1)],[read]])
        words.append(line)
    return words


def workload(words):
    types=Counter(len(row) for w in words for row in w)
    return dict(readings=len(words),edits=types[2]+types[3],settings=types[1]+2*types[2]+14*types[3],
                tokens=types[1]+types[2]+3*types[3],resets=len(words))


def best_errors(bits,target):
    return min(sum(lookup[b]!=t for b,t in zip(bits,target,strict=True))
               for lookup in product(range(2),repeat=2))


def challenges():
    rules=[[[0,1,2],[3,4,5],[6,7,8],[9,10,11]],[[0,1,5],[3,4,2],[6,7,8],[9,10,11]]]
    measures=[[[0]],[[1,0,7],[0,1],[1]]]
    outcomes=Counter()
    denominator=0
    for truth,sign in product((0,1),repeat=2):
        spec=('Subscribe',rules[truth],sign)
        prior=[r.inspect(spec,w)[1] for w in OPEN]
        # Condition on observing zero at both required openings.
        p=1
        for bit in prior:
            p*=1 if bit else 15
        check(p==15,'posterior prior preservation')
        clean=[r.inspect(spec,w)[1] for w in measures]
        for e1,e2 in product((0,1),repeat=2):
            z1,z2=clean[0]^e1,clean[1]^e2
            weight=(1 if e1 else 15)*(1 if e2 else 15)
            outcomes[truth,z1,z2]+=weight
            denominator+=weight
    counts=[[sum(v for key,v in outcomes.items() if key[0]==i and key[j]==1) for i in (0,1)]
            for j in (1,2)]
    joint=sum(max(outcomes[t,a,b] for t in (0,1)) for a,b in product((0,1),repeat=2))
    check(joint==sum(v for (t,a,b),v in outcomes.items() if a^b==t),'parity optimum')
    utility=[Fraction(1,2),Fraction(1,2)-Fraction(1,100),
             Fraction(joint,denominator)-Fraction(2,100)]
    check(utility[-1]>max(utility[:2]),'joint net reward')
    examples=[[[1,0,c],[edit,1],[1-edit]] for edit in (0,1) for c in (0,3)]
    replies={}
    for law in ('Keep','Subscribe','Share'):
        graph=build(law,rules[0] if law!='Keep' else [])
        replies[law]=r.Machine(graph.dump().encode()).run(examples)
        for line,v in zip(examples,replies[law],strict=True):
            path,t=r.inspect((law,rules[0],0),line)
            check(t==v and path[0]==[0]*4,'dynamic collision')
    recorded=dict(two_rules=rules,measures=measures,single_one_counts_per_512=counts,
                  joint_optimal=[joint,denominator],known_keep_rewards=[1]+[1-i/100 for i in (1,2)],
                  witness=examples,raw=replies)
    audit=dict(probability_open_00='15/256',correct=[joint,denominator],reward=list(map(float,utility)),
               witness=replies,extra=r.price(measures),whole=r.price(OPEN+measures))
    return recorded,audit


def panel(g,k,words,baseline):
    spec=source(g,k)
    raw=build(k,spec[1] if k in r.KINDS[3:] else []).dump().encode()
    vm=r.Machine(raw)
    predicted=vm.run(words)
    actual=[]
    checks=[]
    expected=[]
    for word in words:
        path,y=r.inspect(spec,word)
        actual.append(y)
        for j,v in enumerate(path):
            checks.extend(word[:j+1]+[[u]] for u in range(4))
            expected.extend(v)
    check(vm.run(checks)==expected,'all marks')
    true=[bit^spec[2] for bit in predicted]
    check(actual==true,'terminal orientation')
    hits=sum((bit^spec[2])==y for bit,y in zip(baseline,actual,strict=True))
    upper=best_errors(baseline,actual)
    record=dict(g=g,k=k,sign=spec[2],marks=len(checks) if g==96100 else 0,nodes=vm.cost['nodes'],
                digest=r.sha(raw),bytes=len(raw),cells=vm.cost['cells'],hits=len(actual),
                inverted=sum(1-t==u for t,u in zip(true,actual,strict=True)),snapshot=hits,
                irreducible=upper,target=''.join(map(str,actual)),start=''.join(map(str,baseline)),
                inputs=r.sha(words),longest=max(len(r.encode(w)) for w in words),work=workload(words))
    return record,len(checks)


def run(path):
    raw=path.read_bytes()
    checks,joint=challenges()
    rows=[]
    summary={k:Counter() for k in r.KINDS}
    reference=r.Machine(build('Keep').dump().encode())
    bill=Counter()
    for g in range(96100,96108):
        words=goals(g)
        check(len(words)==128 and all(9<=len(z)<=13 for z in words),'goal depths')
        baseline=reference.run(words)
        for k in r.KINDS:
            row,count=panel(g,k,words,baseline)
            rows.append(row)
            bill.update(row['work'])
            summary[k].update(terminal=row['hits'],inverted=row['inverted'],
                              four_mark_entries=count,snapshot=row['snapshot'],min_errors=row['irreducible'],
                              possible_90=int(row['irreducible']<=12))
    check(r.canonical(dict(checks=checks,rows=rows))+b'\n'==raw,'preflight evidence')
    return dict(preflight=r.sha(raw),groups=8,rows=summary,longest=max(v['longest'] for v in rows),
                raw_mark_count=sum(z['marks'] for z in rows),goal_work=bill,joint=joint)


if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('aliases/checks.json')
    print(r.canonical(run(path)).decode())
