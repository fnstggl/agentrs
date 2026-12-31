"""Post-hoc, evaluator-only column ambiguity diagnostic on the active tapes."""
from pathlib import Path
from fractions import Fraction
from itertools import product
import sys
import numpy as np

if __package__:
    from . import check_tariff as t
else:
    import check_tariff as t

c=t.c
check=c.check


def overlap(targets):
    # Inclusive 2.5 radius intervals. Every nonempty common interval
    # contains its largest left endpoint.
    return max(sum(0<=z-u<=5 for z in targets) for u in targets)


def compare(g,k,x,y,j,alternatives):
    spec=c.world(g,k)
    goals=c.goals(g)
    truth=spec['recipe']
    matrix=[c.channels(k,truth,w) for w in x+goals]
    pred=c.forecast(matrix[32:],c.head(matrix[:16],y[:16]))
    rows=[]
    # On switches where two legal demands differ only by silence versus
    # off, concatenate pairs of on and the ambiguous demand.
    on=next(v for v in range(10) if all(a[v]==1 for a in alternatives))
    ambiguous=[v for v in range(10) if {a[v] for a in alternatives}=={-1,0}]
    probes=[[on,on,i,i]*3 for i in ambiguous]
    targets=[]
    for alt in alternatives:
        rec=truth.copy()
        rec[j]=alt
        check(c.legal(rec),'different legal switches')
        counter={**spec,'recipe':rec}
        m=[c.channels(k,rec,w) for w in x]
        check(m[:16]==matrix[:16],'identical columns')
        check([c.clean(counter,w)+v for w,v in zip(x[:16],c.noise(g))]==y[:16],'reports')
        diff=next((i+1 for i in range(16,32) if m[i]!=matrix[i]),None)
        bill=[c.clean(counter,w) for w in goals]
        targets.append(list(map(Fraction,bill)))
        hits=sum(abs(u-z)<=2.5 for u,z in zip(pred,bill))
        rows.append(dict(replacement=alt,actual=truth[j]==alt,first_later_split=diff,
                         frozen=hits,goals=c.sha(bill),
                         witness=[c.clean(counter,q) for q in probes]))
    match=[overlap(y) for y in zip(*targets)]
    check(len(set(tuple(row['witness']) for row in rows))==len(rows),'distinct functions')
    return dict(g=g,law=k,index=j,columns=truth,prefix=c.sha([x[:16],y[:16]]),
                witnesses=probes,
                alternatives=rows,oracle=sum(match),possible=len(goals)*len(rows),
                contested=sum(v<len(rows) for v in match),
                frozen=sum(r['frozen'] for r in rows))


def run(folder):
    patterns=np.array([row for row in product(range(-1,2),repeat=10)
                       if min(row.count(i) for i in (-1,0,1))>=2],np.int8)
    check(len(patterns)==40950,'prior size')
    matches=[]
    ties=[]
    recovered=[0,0]
    for tape,solve in zip(t.archive(folder,'tapes','active'),t.archive(folder,'tree','active'),strict=True):
        g,k=tape['g'],tape['k']
        if k not in c.LAWS[3:]:
            continue
        x,y=t.evidence(tape)
        recipe=c.world(g,k)['recipe']
        counts=t.dictionary(x,patterns)[int(k=='Confirm')]
        cols=np.array([c.channels(k,recipe,w) for w in x])
        sizes=[]
        for i,n in enumerate((16,32)):
            model=solve['caps'][str(n)]['models']['tree']
            recovered[i]+=int(model['kind']==k and sorted(model['recipe'])==sorted(recipe))
            alternatives=[]
            for j in range(3):
                z=(counts[:n]==cols[:n,j:j+1]).all(0)
                same=[r for r in patterns[z].tolist() if r not in recipe or r==recipe[j]]
                check(recipe[j] in same,'missing target')
                alternatives.append(len(same))
                if len(same)>1 and i==0:
                    ties.append(compare(g,k,x,y,j,same))
            sizes.append(alternatives)
        matches.append([g,k,sizes])
    return dict(recovered=recovered,counts=matches,ambiguity=ties)


if __name__=='__main__':
    print(c.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('changeover'))).decode())
