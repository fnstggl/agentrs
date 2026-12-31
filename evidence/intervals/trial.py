"""One public path from evidence to locked arithmetic and delayed state writes."""
from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random
import resource
import sys
import numpy as np
from lab.intervals import trace,build
from lab.rollup import predict,orientation,check
from lab.interval_fit import fit as repair
from rollup.trial import now,since,draw,mark
from work.route import digest,canonical,commit_once
from .host import KINDS,port,labels,goals,reference
from .feasibility import dense,measure

DESIGNS = ('dense','fixed','active')


def load(f):
    return json.loads(Path(f).read_bytes())


def freeze(tree):
    vm = build(tree)
    b = vm.dump().encode()
    return dict(tree=tree,sha=digest(b),size=len(b),nodes=len(vm.ops),cells=len(vm.initial),
                tables=sum(len(a[1]) for op,*a in vm.ops if op=='gather'))


def check_bank(x,y,trees,bank):
    for tree,sign,cost in zip(trees,bank['signs'],bank['costs'],strict=True):
        s,e = orientation(trace(tree,x),y)
        check(s==sign and min(e)==cost)


def choice(x,y,fit,scale=1):
    t = now()
    graph,bank = fit(x,y,scale=scale)
    elapsed = since(t)
    t = now()
    check(graph==bank['survivors'][0] and 0<len(bank['survivors'])<=16)
    check_bank(x,y,bank['survivors'],bank)
    return bank,dict(native=elapsed,check=since(t))


def forecasts(n,bank,pool):
    w = bank['weights']
    check(len(pool)==32 and min(w)>=0 and abs(sum(w)-1)<1.e-10)
    z = [s*trace(t,pool) for t,s in zip(bank['survivors'],bank['signs'],strict=True)]
    info = []
    for j in range(32):
        groups = defaultdict(float)
        for a,p in zip(z,w,strict=True):
            groups[tuple(a[j].tolist())] += p
        h = math.fsum(-p*math.log(p) for p in groups.values() if p>0)
        info.append(dict(i=j,answers=list(groups.items()),entropy=h))
    order = sorted(info,key=lambda a:-a['entropy'])
    picked = [v['i'] for v in order[:(4 if n<16 else 8)]]
    return [pool[i] for i in picked],dict(inputs=digest(canonical(pool)),ranked=order,picked=picked)


def active(g,ask,fit):
    x,y,keys,pending = [],[],[],[]
    early,plans,bill = {},{},{}
    initial = dense(g)[:8]
    for n in range(32):
        if n>=8 and not pending:
            early[n],bill[f'fit{n}'] = choice(x,y,fit)
            t = now()
            rng = Random(14596350+100*g+n)
            pending,plans[n] = forecasts(n,early[n],[draw(rng) for _ in range(32)])
            bill[f'offers{n}'] = since(t)
        t = now()
        lot = initial[n] if n<8 else pending.pop(0)
        keys.append(digest(canonical([x,y,lot,early.get(n),plans.get(n)])))
        y.append(ask(lot))
        x.append(lot)
        bill[f'lot{n+1}'] = since(t)
    return dict(x=x,y=y,keys=keys,bank=early,offers=plans),bill


def terminal(trees,signs,q):
    return np.stack([s*trace(t,q)[:,-1] for t,s in zip(trees,signs,strict=True)])


def score(z,mass):
    check(len(z)==len(mass) and all(type(m) is int and m>0 for m in mass))
    check(z.min()>=-234 and z.max()<=234 and sum(mass)*z.shape[1]<2**63)
    votes = np.zeros((z.shape[1],469),dtype=np.int64)
    j = np.arange(z.shape[1])
    np.add.at(votes,(j,z+234),np.array(mass)[:,None])
    check((votes.sum(1)==sum(mass)).all())
    values = votes[j,z+234].sum(1)
    return dict(utility=values.tolist(),first=int(values.argmax()),
                ceiling=int(votes.max(1).sum()),denominator=sum(mass)*z.shape[1],
                unanimous=int((votes.max(1)==sum(mass)).sum()),answers=digest(z.astype('<i2').tobytes()))


def fit_one(x,y,inverse,support,extra,prior):
    n = len(x)
    check(n==len(y) and n in (16,32))
    inputs = digest(canonical([x,y]))
    costs = {}
    if prior is None:
        bank,costs['base'] = choice(x,y,inverse)
    else:
        bank = prior
        check_bank(x,y,bank['survivors'],bank)
    t = now()
    graphs,record = repair(x,y)
    costs['repair'] = since(t)
    graphs['search'] = bank['survivors'][0]
    large = None
    if extra:
        large,costs['extended'] = choice(x,y,inverse,10)
        graphs['extended'] = large['survivors'][0]
    t = now()
    trees,stats = support(x,y,scale=10,limit=4096)
    costs['support'] = since(t)
    t = now()
    expected = None
    if trees and stats['posterior_complete']:
        check_bank(x,y,trees,stats)
        check(len(trees)==stats['canonical'] and sum(stats['masses'])==stats['total_mass'])
        pool = np.random.default_rng(14696350).integers(-3,4,size=(2048,13,6),dtype=np.int64)
        expected = score(terminal(trees,stats['signs'],pool),stats['masses'])
        graphs['pool'] = trees[expected['first']]
    else:
        graphs['pool'] = graphs['search']
    costs['pool'] = since(t)
    t = now()
    locks = {arm:freeze(tree) for arm,tree in graphs.items()}
    costs['freeze'] = since(t)
    return dict(prefix=inputs,graphs=locks,local=record,bank=bank,extended=large,
                trees=trees,stats=stats,forecast=expected),costs


def deploy(graph,x,y,q,truth):
    raw = build(graph['tree']).dump()
    check(freeze(graph['tree'])==graph and digest(raw.encode())==graph['sha'])
    train = predict(raw,x)
    z = predict(raw,q)
    check(np.array_equal(train,trace(graph['tree'],x)) and np.array_equal(z,trace(graph['tree'],q)))
    s,e = orientation(train,y)
    return dict(mark(s*z,truth),sha=graph['sha'],sign=s,errors=e)


def judge(g,k,tape,models,n):
    t = now()
    x,y = tape['x'][:n],tape['y'][:n]
    check(len(x)==len(y)==n and labels(g,k,x)==y)
    q = goals(g)
    truth = np.asarray(labels(g,k,q))
    r,s = reference(g,k)
    check(np.array_equal(s*predict(build(r).dump(),q),truth))
    slots = dict(scores={},bound=None,truth=digest(canonical(truth.tolist())))
    bill = dict(reference=since(t))
    for m,record in models.items():
        m = int(m)
        if m>n:
            continue
        check(record['prefix']==digest(canonical([x[:m],y[:m]])))
        for name,chosen in record['graphs'].items():
            key = name+'-'+str(m)
            t = now()
            out = deploy(chosen,x,y,q,truth)
            bill[key] = since(t)
            if n==m and name=='local':
                check(min(out['errors'])==record['local']['best_paid'])
            if n==m and name=='search':
                check(min(out['errors'])==record['bank']['costs'][0])
            slots['scores'][key] = out
        if n==m and record['forecast'] is not None:
            t = now()
            z = terminal(record['trees'],record['stats']['signs'],q)
            check(np.any((z==truth[:,-1]).all(1)))
            value = score(z,record['stats']['masses'])
            winner = record['forecast']['first']
            check(np.array_equal(z[winner],np.asarray(slots['scores']['pool-'+str(m)]['answers'])[:,-1]))
            slots['bound'] = dict(value,chosen=winner)
            bill['bound'] = since(t)
    return slots,bill


def code():
    files = ['intervals/'+p for p in ('plan.md','screen.md','optimizer.md','host.py','feasibility.py',
                                      'search.py','search.cpp','probes.json','trial.py','alternatives.cpp')]
    files += ['lab/'+p for p in ('context_credit.py','interval_fit.py','intervals.py','capture.py',
                                 'graph.py','integer_batch.py','rollup.py')]
    files += ['capture/host.py','rollup/trial.py','bookflow/compile.py','work/route.py']
    return {f:digest(Path(f).read_bytes()) for f in files}


def run(root,mode,design,lo=0,hi=16):
    check(design in DESIGNS and mode in ('fit','16','32') and 0<=lo<hi<=16)
    stamp = code()
    if mode=='fit':
        from .search import fit,support
    else:
        check(stamp==load(root/'fit'/design/'key'))
    folder = root/mode/design
    folder.mkdir(parents=True,exist_ok=True)
    commit_once(folder/'key',canonical(stamp))
    for g in range(lo,hi):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            if mode=='fit':
                t = now()
                if design=='dense':
                    # Reuse only the measured portion of the earlier diagnostic.
                    tape = load(root/'visibility'/name)[0]['dense']
                    bills = dict(reload=since(t))
                elif design=='fixed':
                    tape = measure(port(g,k),load('intervals/probes.json'))
                    bills = dict(acquire=since(t))
                else:
                    tape,bills = active(g,port(g,k),fit)
                data = dict(tape=tape,models={})
                for n in (16,32):
                    prior = tape.get('bank',{}).get(n)
                    extra = design=='active' and k in KINDS[3:]
                    model,bills[str(n)] = fit_one(tape['x'][:n],tape['y'][:n],fit,support,extra,prior)
                    data['models'][n] = model
            else:
                src = load(root/'fit'/design/name)[0]
                data,bills = judge(g,k,src['tape'],src['models'],int(mode))
                data['lock'] = digest(canonical(src))
            bills['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            commit_once(dest,canonical([data,bills]))
        print(mode,design,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:]))
