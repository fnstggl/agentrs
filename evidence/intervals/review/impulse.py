"""Check saved evaluator witnesses. Only --measure requests fresh clone responses."""
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
if __package__:
    from . import interval_check as v
else:
    import interval_check as v


def after(kind,a,b):
    if kind=='cascade':
        return a-(b if a>=0 else 0)
    v.check(kind=='feedback','law')
    return (a if b>=0 else 0)-(b if a>=0 else 0)


def candidate(kind,tree):
    ternary = sorted(product((-1,0,1),repeat=6),key=lambda row:sum(x!=0 for x in row))
    for i,row in enumerate(ternary[1:],1):
        a,b = (int(v.arithmetic(t,np.array(row))) for t in (tree[1],tree[3]))
        final = after(kind,a,b)
        if final:
            return i,tuple(row),a,b,final
    return len(ternary)-1,None,None,None,None


def review(summary,measure=False):
    missing = [f"{r['g']}-{k}" for r in summary for k in v.KINDS[3:] if not r[k]['final']]
    here = Path(__file__).parent
    receipt = v.read(here/'interval_check.json')
    v.check(v.sha(summary)==receipt['summary'] and missing==receipt['missing_final'] and
            len(missing)==10,'supplement scope')
    samples,checks,acquired = {},0,0
    for name in missing:
        ordinal,kind = name.split('-')
        g = int(ordinal)
        tree,s = v.laws(g)[kind]
        tested,row,a,b,final = candidate(kind,tree)
        checks += tested
        if row is None:
            samples[name] = dict(tested=tested,probes=None)
            continue
        x = np.zeros((3,8,6),dtype=int)
        x[:2] = v.OPEN
        x[2,0] = row
        body = json.loads(v.build(tree).dump())
        y = s*v.execute(tree,body,x)
        v.check(np.array_equal(x[0,1:],x[2,1:]) and y[0,-1]==0 and
                np.all(y[2,1:]==s*final) and s*final!=0,'zero continuation')
        if measure:
            from intervals.host import port
            ask = port(g,kind)
            measured = [ask(log) for log in x.tolist()]
            v.equal(measured,y.tolist(),'supplement port responses')
        acquired += 1
        samples[name] = dict(tested=tested,ab=[a,b],unsigned_final=final,sign=s,
                             program=v.sha(body),probes=v.measure(x,y))
    lots = 3*acquired
    return dict(source=v.sha(summary),results=samples,arithmetic_candidates=checks,
                cost=dict(clones=acquired,resets=lots,commissioning=2*acquired,
                          settings=48*lots,tokens=16*lots,replies=8*lots))


if __name__=='__main__':
    folder = Path(__file__).parent
    result = review(v.read(v.ROOT/'intervals/visibility.json'),sys.argv[1:]==['--measure'])
    if len(sys.argv)==1:
        v.equal(result,v.read(folder/'impulse.json'),'saved clone transcript')
        print(v.sha(result))
    else:
        v.check(sys.argv[1:]==['--measure'],'pass --measure to repeat the supplemental inquiries')
        print(v.canonical(result).decode())
