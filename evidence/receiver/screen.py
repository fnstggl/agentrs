"""Record the same paid prefixes for direct and conditional policy reconstruction."""
from pathlib import Path
import json
import resource
import sys
import numpy as np
from lab.patch_flow import build,fit,evaluate,LINEAR,ROUTE,check
from lab.receiver_probe import charges
from work.route import canonical,digest,commit_once
from rollup.practice import now,since
from .host import KINDS,goals,answers,port,reference
from .review.fixed import fixed
from .review.solver import Posterior,fit as solve,signature

BUYERS = ('fixed','entropy')


def load(path):
    return json.loads(Path(path).read_bytes())


def code():
    paths = ('receiver/host.py','receiver/plan.md','receiver/screen.md','receiver/screen.py',
             'receiver/review/solver.cpp','receiver/review/solver.py','receiver/review/fixed.py',
             'lab/receiver_probe.py','lab/patch_flow.py','lab/graph.py','lab/integer_batch.py',
             'bookflow/compile.py','rollup/practice.py','work/route.py')
    return {p:digest(Path(p).read_bytes()) for p in paths}


def acquire(buyer,ask):
    design = fixed()
    x,y,events,times = [],[],[],[]
    if buyer=='entropy':
        p = Posterior()
    for i in range(32):
        info = {}
        if buyer=='fixed' or i<2:
            q = design[i]
        else:
            q,info = p.propose()
            times.append(info.pop('cpu_ns'))
        events.append(dict(before=digest(canonical([x,y,q,info])),stats=info))
        bit = ask(q.copy())
        if buyer=='entropy':
            p.append(q,bit)
        x.append(q)
        y.append(bit)
    return dict(x=x,y=y,events=events,bill=charges(x)),times


def freeze(model):
    vm = build(model)
    raw = vm.dump().encode()
    return dict(model=model,sha=digest(raw),size=len(raw),nodes=len(vm.ops),cells=len(vm.initial))


def lock(x,y):
    models = dict(start=LINEAR,direct=ROUTE if y[0]!=y[1] else LINEAR)
    stats,bill = {},{}
    for name,scale in [('prior',1),('extended',4)]:
        t = now()
        m,s = solve(x,y,scale)
        elapsed = since(t)
        bill[name] = dict(time=elapsed,cpu_ns=s.pop('cpu_ns'))
        models[name] = m
        stats[name] = s
    check(stats['prior']['count']==stats['extended']['count'])
    t = now()
    graphs = {k:freeze(m) for k,m in models.items()}
    bill['compile'] = since(t)
    return dict(prefix=digest(canonical([x,y])),graphs=graphs,stats=stats),bill


def grade(g,k,n,record):
    x,y = [record['tape'][v][:n] for v in ('x','y')]
    check(answers(g,k,x)==y)
    q = goals(g)
    truth = np.asarray(answers(g,k,q))
    expected,correct = reference(g,k)
    check(evaluate(build(expected).dump(),correct,q).tolist()==truth.tolist())
    other = 'recheck' if k=='latch' else 'latch'
    focus = truth!=np.asarray(answers(g,other,q)) if k in KINDS[3:] else np.zeros_like(truth,dtype=bool)
    output = dict(lock=digest(canonical(record['locks'])),truth=digest(canonical(truth.tolist())),
                  split=int(focus.sum()),scores={})
    for v,a in record['locks'].items():
        m = int(v)
        if m>n:
            continue
        check(a['prefix']==digest(canonical([x[:m],y[:m]])))
        for name,entry in a['graphs'].items():
            model = entry['model']
            check(freeze(model)==entry)
            raw = build(model).dump()
            sign,cost = fit(raw,x,y)
            if n==m and name in a['stats']:
                check(min(cost)==0 and a['stats'][name]['sign']==sign)
            z = evaluate(raw,sign,q)
            hit = z==truth
            same = model[0]==expected[0]
            output['scores'][name+'-'+v] = dict(sha=entry['sha'],sign=sign,paid=cost,
                   hits=int(hit.sum()),parts=hit.reshape(4,64).sum(1).tolist(),focus=int(hit[focus].sum()),
                   short=sign==correct and signature(model)==signature(expected),
                   full=sign==correct and signature(model,True)==signature(expected,True),
                   mode=same,approve=model[1]==expected[1],renew=model[2]==expected[2],answers=z.tolist())
    return output


def run(root,buyer,phase):
    check(buyer in BUYERS and phase in ('buy','16','32'))
    stamp = code()
    base = root/phase/buyer
    base.mkdir(exist_ok=True,parents=True)
    if phase!='buy':
        folder = root/'buy'/buyer
        check(load(folder/'key')==stamp and len(list(folder.glob('*.json')))==80)
    commit_once(base/'key',canonical(stamp))
    for g in range(16):
        for k in KINDS:
            file = f'{g}-{k}.json'
            dest = base/file
            if dest.exists():
                continue
            t = now()
            bill = {}
            if phase=='buy':
                tape,elapsed = acquire(buyer,port(g,k))
                bill.update(acquire=since(t),inference_ns=elapsed)
                data = dict(tape=tape,locks={})
                for n in (16,32):
                    data['locks'][str(n)],bill[str(n)] = lock(tape['x'][:n],tape['y'][:n])
            else:
                data = grade(g,k,int(phase),load(folder/file)[0])
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([data,bill]))
        print(buyer,phase,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
