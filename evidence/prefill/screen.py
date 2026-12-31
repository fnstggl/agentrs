"""Structural choices consume only the chronological public words and replies."""
from pathlib import Path
import json
import resource
import sys
import numpy as np
from lab.prefill import check,FLAT,build,results
from lab.infix import orientation,apply_head
from lab.bindings import infer,unpack
from work.route import canonical,digest,commit_once
from rollup.practice import now,since
from .inquiry import acquire,BUYERS,charges
from .host import KINDS,goals,answers,reference,port


def load(path):
    return json.loads(Path(path).read_bytes())


def freeze(model):
    vm = build(model)
    raw = vm.dump().encode()
    return dict(model=model,sha=digest(raw),cells=len(vm.initial),nodes=len(vm.ops),size=len(raw))


def fit(x,y):
    from .review.prior import fit as solve
    flag,shift,*_ = unpack(x,y)
    models = dict(start=FLAT,direct=['flat',shift,[],[]])
    info,bill = {},{}
    for name in ('random','local','prior','extended'):
        t = now()
        if name in ('random','local'):
            model,stats = infer(x,y,name)
        else:
            model,stats = solve(x,y,scale=1 if name=='prior' else 4)
            check(len(stats['survivors'])==len(stats['weights'])>0)
            check(abs(sum(stats['weights'])-1)<1.e-6)
        models[name] = model
        info[name] = stats
        bill[name] = since(t)
    t = now()
    graphs = {n:freeze(m) for n,m in models.items()}
    bill['lock'] = since(t)
    return dict(prefix=digest(canonical([x,y])),graphs=graphs,stats=info),bill


def price(graph,x,y,q,truth):
    model = graph['model']
    check(freeze(model)==graph)
    raw = build(model).dump()
    flag,errs = orientation(results(raw,x),y)
    z = apply_head(results(raw,q),flag)
    return dict(sha=graph['sha'],flag=flag,paid=errs,hits=int((z==truth).sum()),
                loss=int(np.abs(z-truth).sum()),answers=z.tolist())


def links(model):
    mode,s,w,r = model
    if mode=='flat':
        return np.zeros((21,21),dtype=bool)
    return np.equal.outer(w,r)


def measure(g,k,tape,locks,n):
    t = now()
    x,y = tape['x'][:n],tape['y'][:n]
    check(len(x)==len(y)==n and answers(g,k,x)==y)
    q = goals(g)
    truth = np.asarray(answers(g,k,q))
    privileged,expected = reference(g,k)
    check(apply_head(results(build(privileged).dump(),q),expected).tolist()==truth.tolist())
    target = links(privileged)
    out = dict(scores={},truth=digest(canonical(truth.tolist())),lock=digest(canonical(locks)))
    bill = dict(reference=since(t))
    for m,lock in locks.items():
        if int(m)>n:
            continue
        check(lock['prefix']==digest(canonical([x[:int(m)],y[:int(m)]])))
        for arm,graph in lock['graphs'].items():
            t = now()
            s = price(graph,x,y,q,truth)
            if int(m)==n and arm in lock['stats']:
                check(min(s['paid'])==lock['stats'][arm]['cost'])
            predicted = links(graph['model'])
            s.update(correct=int((target&predicted).sum()),extra=int((predicted&~target).sum()),
                     missing=int((target&~predicted).sum()),mode=graph['model'][0]==privileged[0])
            name = arm+'-'+m
            out['scores'][name] = s
            bill[name] = since(t)
    return out,bill


def code():
    files = ('prefill/screen.py','prefill/screen.md','prefill/inquiry.py','prefill/host.py','prefill/plan.md',
             'prefill/binding.md','prefill/review/structured.py','prefill/review/probes.json',
             'prefill/review/prior.cpp','prefill/review/prior.py','lab/bindings.py','lab/prefill.py',
             'lab/infix.py','lab/graph.py','lab/integer_batch.py','infix/host.py','bookflow/compile.py',
             'rollup/practice.py','work/route.py')
    return {p:digest(Path(p).read_bytes()) for p in files}


def run(root,buyer,phase,lo=0,hi=16):
    check(buyer in BUYERS and phase in ('buy','16','32') and 0<=lo<hi<=16)
    stamp = code()
    if phase!='buy':
        check(load(root/'buy'/buyer/'key')==stamp)
    folder = root/phase/buyer
    folder.mkdir(parents=True,exist_ok=True)
    commit_once(folder/'key',canonical(stamp))
    for g in range(lo,hi):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            t = now()
            if phase=='buy':
                tape,bill = acquire(port(g,k),buyer)
                check(charges(tape['x'])==tape['bill'])
                data = dict(tape=tape,locks={})
                for n in ('16','32'):
                    data['locks'][n],bill[n] = fit(tape['x'][:int(n)],tape['y'][:int(n)])
            else:
                saved = load(root/'buy'/buyer/name)[0]
                data,bill = measure(g,k,saved['tape'],saved['locks'],int(phase))
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([data,bill]))
        print(buyer,phase,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:]))
