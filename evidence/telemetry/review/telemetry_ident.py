"""Count compatible detectors for a fixed clean history by inclusion-exclusion."""
from collections import Counter
from functools import reduce
from itertools import combinations
from math import comb
from operator import or_
from pathlib import Path
import argparse
if __package__:
    from . import telemetry_orders as orders
else:
    import telemetry_orders as orders
s=orders.s
require=s.require

def constraints(x,z,posted):
    # Each candidate edge is represented first as the set of frame IDs
    # where it would fire, conditional on the putative logger's memory.
    columns=[0]*16
    events=0
    for j,(w,y) in enumerate(zip(x,z,strict=True)):
        previous=0
        for i,(a,b) in enumerate(zip(w,y,strict=True)):
            position=1<<(8*j+i)
            for d in range(16):
                if ((a^previous)>>d)&1:
                    columns[d]|=position
            if b:
                events|=position
            if b or not posted:
                previous=a
    patterns=[columns[i]&columns[j] for i,j in combinations(range(16),2)]
    allowed=sum(1<<i for i,p in enumerate(patterns) if not p&~events)
    rules=set()
    while events:
        event=events&-events
        rules.add(allowed&sum(1<<i for i,p in enumerate(patterns) if p&event))
        events-=event
    return allowed,rules


def reduce_rules(rules):
    minimal=[]
    for c in sorted(rules,key=int.bit_count):
        if not any((a&c)==a for a in minimal):
            minimal.append(c)
    forced=reduce(or_,(c for c in minimal if c.bit_count()==1),0)
    return forced,[c for c in minimal if c.bit_count()!=1]


def exact(allowed,rules,n=16):
    """Number of n-subsets of allowed intersecting each supplied requirement."""
    require(all((c&~allowed)==0 for c in rules),'clause outside candidates')
    forced,remain=reduce_rules(rules)
    pool=allowed.bit_count()-forced.bit_count()
    left=n-forced.bit_count()
    if left<0 or pool<left or 0 in rules:
        return 0
    # A violation prohibits *all* edges in the corresponding requirement.
    # For identical unions of prohibited sets combine alternating signs.
    signs={0:1}
    for c in remain:
        extra=Counter()
        for prohibited,coefficient in signs.items():
            union=prohibited|c
            if pool-union.bit_count()>=left:
                extra[union]-=coefficient
        for u,v in extra.items():
            signs[u]=signs.get(u,0)+v
            if not signs[u]:
                del signs[u]
    return sum(v*comb(pool-u.bit_count(),left) for u,v in signs.items())


def witness(site,policy,edges):
    # Give a legal alternative observation separating any distinct devices.
    diff=set(site.edges)^set(edges)
    if diff:
        w=[min(diff)]+[0]*7
    else:
        m=min(edges)
        w=[m&-m,m^(m&-m)]+[0]*6
    require(site.clean([w])!=s.clean([w],edges,policy),'failed separator')
    return w


def check_count(x,z,site,policy,row):
    allowed,rules=constraints(x,z,policy)
    require(row['allowed']==allowed.bit_count() and row['clauses']==len(rules),'preprocessing')
    count=exact(allowed,rules)
    lo,hi=row['low'],row['high']
    require(0<=lo<=count<=hi and 0<=row['visits']<=200000,'count range')
    if row['visits']<200000:
        require(lo==hi,'uncensored')
    if policy==site.posted:
        installed=sum(1<<s.PAIRS.index(v) for v in site.edges)
        require(not installed&~allowed and all(installed&c for c in rules) and count>0,'membership')
    example=row['examples']
    require(len(example)==len(set(map(tuple,example)))==min(2,lo),'examples')
    alternate=None
    for edges in example:
        require(len(edges)==16 and s.clean(x,edges,policy)==z,'wrong alternative')
        if policy!=site.posted or tuple(edges)!=site.edges:
            alternate=witness(site,policy,edges)
    return count,lo!=hi,int(alternate is not None)


def audit(folder,buyer):
    tapes=s.read(folder,'tapes-'+buyer)
    records=s.read(folder,'ident-'+buyer)
    ledger=[]
    reports={n:Counter() for n in ('16','32')}
    costs=[]
    for key,r in records.items():
        tape=tapes[key]
        x,_=orders.verify(tape)
        require(tape['sha']==r['sha'],'origin')
        g,k=key
        if k not in ('Adjacent','Posted'):
            require(set(r)=={'g','k','sha'},'control')
            continue
        site=s.instance(g,k)
        z=site.clean(x)
        earlier=None
        for n in reports:
            totals=reports[n]
            costs.append(r[n]['cost'])
            candidate=r[n]['count']
            require(set(candidate)=={'Adjacent','Posted'},'policy')
            values=[]
            shown=0
            for label in ('Adjacent','Posted'):
                count,censored,alt=check_count(x[:int(n)],z[:int(n)],site,label=='Posted',candidate[label])
                values.append(count)
                totals['censored']+=censored
                shown+=alt
            if earlier is not None:
                require(all(a<=b for a,b in zip(values,earlier)),'nested support')
            earlier=values
            total=sum(values)
            require(total>0,'no true device')
            totals['unique']+=total==1
            totals['cases']+=1
            totals['wrong_policy_feasible']+=min(values)>0
            totals['nonunique']+=total>1
            totals['alternate_shown']+=shown>0
            totals['max_total']=max(totals['max_total'],total)
            require(shown or total==1 or any(t['low']<t['high'] for t in candidate.values()),
                    'missing collision witness')
            ledger.append([g,k,int(n),*values])
    return dict(ident=s.sha(list(records.values())),tapes=s.sha(list(tapes.values())),
                checks=reports,rows=ledger,cost=s.timing(costs))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('telemetry'))
    parser.add_argument('buyers',nargs='*')
    args=parser.parse_args()
    print(s.canonical({b:audit(args.root,b) for b in args.buyers or s.BUYERS}).decode())
