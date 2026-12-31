"""Evaluator-only visibility checks on fresh clones with separate charges."""
from itertools import combinations
from pathlib import Path
import sys
import resource
import numpy as np
from lab.infix import build,results,orientation,apply_head,check
from rollup.practice import now,since
from work.route import digest,canonical,commit_once
from .host import port,reference,goals,answers,word,KINDS,OPENINGS,parse

OLD = ['immediate',list(range(21))]
MEANINGS = [1,5,6,0,4,3,2]


def buy(ask,queries):
    x,y,events = [],[],[]
    for q in queries:
        events.append(digest(canonical([x,y,q])))
        y.append(ask(q))
        x.append(q)
    size = sum(map(len,x))
    return dict(x=x,y=y,keys=events,tokens=size,buttons=size-len(x),replies=len(x),resets=len(x))


def probes(table):
    i,j,h = table.index(0),table.index(15),table.index(3)
    return [*OPENINGS,word(1,(i,2)),word(1,(i,2),(j,6)),word(1,(j,6)),
            word(4,(h,3)),word(4,(h,3),(h,2)),word(1,(h,2))]


def collision(x,y):
    z = results(build(OLD).dump(),x)
    return next(([i,j,int(z[i])] for i,j in combinations(range(len(x)),2)
                 if z[i]==z[j] and y[i]!=y[j]),None)


def case(g,k):
    model,rev = reference(g,k)
    vm = build(model)
    raw = vm.dump()
    old = build(OLD).dump()
    tests = []
    witness = None
    if k in KINDS[3:]:
        paid = buy(port(g,k),probes(model[1]))
        tests.append(paid)
        expected = [1,1,6,1,0 if k=='priority' else 3,0]
        check(apply_head(np.array(paid['y'][2:]),rev).tolist()==expected)
        witness = collision(paid['x'],paid['y'])
        if witness is None:
            key = next(j for j,c in enumerate(model[1]) if c%7!=j%7)
            extra = buy(port(g,k),[*OPENINGS,word(1,(key,5)),word(MEANINGS[key%7])])
            tests.append(extra)
            witness = collision(extra['x'],extra['y'])
        check(witness is not None)
    else:
        tests.append(buy(port(g,k),OPENINGS))
    for t in tests:
        x,y = t['x'],t['y']
        f = results(raw,x)
        r,err = orientation(f,y)
        check(r==rev and err[int(rev)]==0 and err[1-int(rev)]>0)
        check(apply_head(f,r).tolist()==y==answers(g,k,x))
        flag,loss = orientation(results(old,x),y)
        t.update(errors=err,installed=loss,old_flag=flag)
    isolated = [word(1,(j,5)) for j in range(21)]
    first = results(raw,isolated)
    check(first.tolist()==[MEANINGS[t%7] for t in model[1]])
    check(first.tolist()==[parse(*model,w) for w in isolated])
    q = goals(g)
    z = apply_head(results(raw,q),rev)
    check(z.tolist()==answers(g,k,q))
    shifted = (1+z)%7
    check(not np.any(shifted==z))
    baseline = results(old,q)
    return dict(tests=tests,witness=witness,sha=digest(raw.encode()),cells=len(vm.initial),
                nodes=len(vm.ops),tables=sum(len(a[1]) for op,*a in vm.ops if op=='gather'),
                size=len(raw),isolated=first.tolist(),targets=digest(canonical(z.tolist())),
                wrong=int((shifted==z).sum()),installed=int((baseline==z).sum()),
                refit=int((apply_head(baseline,tests[0]['old_flag'])==z).sum()))


def run(dest):
    files = ('infix/host.py','infix/plan.md','infix/preflight.md','infix/preflight.py',
             'lab/infix.py','lab/integer_batch.py','lab/graph.py','bookflow/compile.py')
    dest.mkdir(parents=True,exist_ok=True)
    commit_once(dest/'key',canonical({k:digest(Path(k).read_bytes()) for k in files}))
    for g in range(16):
        path = dest/f'{g}.json'
        if path.exists():
            continue
        t = now()
        data = {k:case(g,k) for k in KINDS}
        a,b = (data[k] for k in KINDS[3:])
        check(a['isolated']==b['isolated'])
        check(a['tests'][0]['x']==b['tests'][0]['x'])
        u,v = a['tests'][0]['y'],b['tests'][0]['y']
        check(u[:6]==v[:6] and u[6]!=v[6] and u[7]==v[7])
        commit_once(path,canonical([data,dict(elapsed=since(t),
                    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]))
        print(g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
