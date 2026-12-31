"""A single inquiry placed before or after the lock. All arms use pooled fitting."""
from collections import defaultdict
from math import fsum,log
from pathlib import Path
from random import Random
import resource
import sys
import numpy as np
from lab.capture import trace
from lab.rollup import check
from rollup.trial import draw,now,since
from work.route import canonical,commit_once,digest
from .benchmark import fingerprint,load,deploy
from .host import KINDS,port,labels,goals
from .support import fit,toy,score,terminals,LIMIT

METHODS = ('original','blind','entropy','value','late','repeat')


def offers(g,original):
    rng = Random(13274310+g)
    return [original]+[draw(rng) for _ in range(31)]


def evaluate(outputs,z,mass):
    check(len(outputs)==len(z)==len(mass))
    total = sum(mass)
    best = score(z,mass)
    initial = best['utility'][best['best']]
    events = []
    for panel in outputs.transpose(1,0,2):
        groups = defaultdict(list)
        for i,row in enumerate(panel):
            groups[tuple(row.tolist())].append(i)
        values = []
        for reply,selected in groups.items():
            weight = [mass[i] for i in selected]
            if len(selected)==1:
                winner,utility = selected[0],sum(weight)*z.shape[1]
            else:
                r = score(z[selected],weight)
                winner,utility = selected[r['best']],r['utility'][r['best']]
            values.append([reply,sum(weight),winner,utility])
        entropy = fsum(-p*log(p) for p in (row[1]/total for row in values))
        utility = sum(row[3] for row in values)
        events.append(dict(predictions=values,entropy=entropy,utility=utility))
    # Conditioning on one answer restricts which programs can be selected.
    return dict(before=initial,denominator=best['denominator'],events=events,
                value=max(range(len(events)),key=lambda i:events[i]['utility']),
                entropy=max(range(len(events)),key=lambda i:events[i]['entropy']))


def choose(x,y,slate,solver):
    check(len(x)==len(y)==15 and len(slate)==32)
    t = now()
    programs,stats = solver(x,y,scale=10,limit=LIMIT)
    cost = dict(fit=since(t))
    t = now()
    decision = dict(prefix=digest(canonical([x,y])),options=digest(canonical(slate)),stats=stats,
                    programs=programs)
    if not programs or stats['sign_tie']:
        decision.update(fallback=True,entropy=0,value=0)
    else:
        check(stats['posterior_complete'])
        signs = stats['signs']
        forecasts = np.stack([s*trace(tree,slate) for s,tree in zip(signs,programs,strict=True)])
        z = terminals(programs,signs,toy())
        decision.update(fallback=False,**evaluate(forecasts,z,stats['masses']))
    cost['score'] = since(t)
    return decision,cost


def branch(g,k,method,tape,slate,decision,solver,inverse):
    original = tape['x']
    x = original.copy()
    if method in ('blind','value','entropy'):
        x[15] = slate[1 if method=='blind' else decision[method]]
    elif method=='late':
        x[24] = slate[decision['value']]
    elif method=='repeat':
        x[16:] = x[:16]
    else:
        check(method=='original')
    ask = None if method=='original' else port(g,k)
    y,locks,charges,commits = [],{},dict(),[]
    for i,lot in enumerate(x):
        t = now()
        commits.append(digest(canonical([x[:i],y,lot])))
        answer = ask(lot) if ask else tape['y'][i]
        if i<15 or lot==original[i]:
            check(answer==tape['y'][i])
        if i==15:
            check(decision['prefix']==digest(canonical([x[:i],y])))
        y.append(answer)
        charges['lot'+str(i+1)] = since(t)
        n = i+1
        if n in (16,24,32):
            start = now()
            _,native = inverse(x[:n],y)
            charges['native'+str(n)] = since(start)
            plan,charges['pooled'+str(n)] = fit(x[:n],y,native,solver)
            locks[n] = dict(sha=digest(canonical(plan)),prefix=plan['prefix'],graph=plan['graph'],
                            fallback=plan['fallback'],count=plan['stats']['canonical'],
                            mass=plan['stats']['total_mass'])
    return dict(x=x,y=y,commits=commits,locks=locks,purchases=32 if ask else 0),charges


def judge(g,k,cases,root):
    t = now()
    q = goals(g)
    truth = np.asarray(labels(g,k,q))
    results,costs = {},dict(host=since(t))
    for method in METHODS:
        book = cases[method]
        x,y = book['x'],book['y']
        check(labels(g,k,x)==y)
        scored = {}
        for n,lock in book['locks'].items():
            m = int(n)
            check(lock['prefix']==digest(canonical([x[:m],y[:m]])))
            for cap in (16,24,32):
                if cap<m:
                    continue
                key = f'{n}-{cap}'
                t = now()
                r = deploy(lock['graph'],x[:cap],y[:cap],q,truth)
                costs[method+'/'+key] = since(t)
                if method=='original' and 24 not in (m,cap):
                    prior = load(root/'support'/str(cap)/'paired'/f'{g}-{k}.json')[0]
                    check(prior['scores'][n]==r)
                r.update(answers=digest(canonical(r['answers'])))
                scored[key] = r
        results[method] = scored
    return dict(arms=results,truth=digest(canonical(truth.tolist())),lock=digest(canonical(cases))),costs


def run(root,mode,lo=0,hi=16):
    check(mode in ('fit','grade') and 0<=lo<hi<=16)
    if mode=='fit':
        from .search import support,fit as native
    folder = root/'timing'
    folder.mkdir(exist_ok=True,parents=True)
    files = fingerprint()
    check(files==load(root/'paired/key'))
    for f in ('capture/timing.md','capture/timing.py','capture/support.py'):
        files[f] = digest(Path(f).read_bytes())
    commit_once(folder/'key',canonical(files))
    for g in range(lo,hi):
        for k in KINDS:
            name = f'{g}-{k}.json'
            tape = load(root/'paired'/name)[0]
            decision = folder/f'{g}-{k}-plan.json'
            record = folder/name
            grade = folder/f'{g}-{k}-grade.json'
            if mode=='fit':
                slate = offers(g,tape['x'][15])
                if not decision.exists():
                    commit_once(decision,canonical(choose(tape['x'][:15],tape['y'][:15],slate,support)))
                policy = load(decision)[0]
                check(digest(canonical(slate))==policy['options'])
                if not record.exists():
                    cases,costs = {},{}
                    for method in METHODS:
                        cases[method],costs[method] = branch(g,k,method,tape,slate,policy,support,native)
                    costs['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    commit_once(record,canonical([dict(plan=digest(canonical(policy)),cases=cases),costs]))
            elif not grade.exists():
                data = load(record)[0]
                check(data['plan']==digest(canonical(load(decision)[0])))
                out,bill = judge(g,k,data['cases'],root)
                bill['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                commit_once(grade,canonical([out,bill]))
        print(mode,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
