"""Full prior when affordable. Commit decisions on mock inputs before upper diagnostics."""
from pathlib import Path
import json
import resource
import sys
import numpy as np
from lab.capture import trace
from lab.rollup import check,orientation
from work.route import digest,canonical,commit_once
from .benchmark import fingerprint,load,prefix
from .control import DESIGNS,deploy,freeze,now,since
from .host import goals,labels,KINDS

LIMIT = 4096


def toy():
    z = np.random.default_rng(13174310)
    return z.integers(-3,4,size=(2048,13,6),dtype=np.int64)


def terminals(trees,signs,x):
    return np.array([s*trace(t,x)[:,-1] for t,s in zip(trees,signs,strict=True)],dtype=np.int16)


def score(z,mass):
    check(z.ndim==2 and z.dtype.kind=='i' and z.min()>=-6 and z.max()<=6)
    check(len(z)==len(mass) and all(type(n) is int and n>0 for n in mass))
    total = sum(mass)
    check(total*z.shape[1]<2**63)
    hist = np.zeros((z.shape[1],13),dtype=np.int64)
    j = np.arange(z.shape[1])
    np.add.at(hist,(j,z+6),np.asarray(mass)[:,None])
    check((hist.sum(1)==total).all())
    q = hist[j,z+6].sum(1)
    best = int(np.argmax(q))
    return dict(best=best,utility=q.tolist(),ceiling=int(hist.max(1).sum()),
                unanimous=int((hist.max(1)==total).sum()),denominator=total*z.shape[1],
                answers=digest(z.astype('<i2').tobytes()))


def fit(x,y,source,solver):
    start = now()
    trees,stats = solver(x,y,scale=10,limit=LIMIT)
    cost = dict(search=since(start))
    t = now()
    plan = dict(support=trees,stats=stats,prefix=digest(canonical([x,y])))
    if trees is None or not trees or stats['sign_tie']:
        reason = 'incomplete' if trees is None else 'empty' if not trees else 'unresolved sign'
        plan.update(fallback=reason,graph=freeze(source['survivors'][0]))
        cost['select'] = since(t)
        return plan,cost
    check(stats['complete'] and stats['canonical']==len(trees))
    mass = stats['masses']
    check(sum(mass)==stats['total_mass'])
    for tree,sign,err in zip(trees,stats['signs'],stats['costs'],strict=True):
        s,e = orientation(trace(tree,x),y)
        check(err==min(e)==0 and s==sign)
    cost['audit'] = since(t)
    start = now()
    probe = toy()
    evals = score(terminals(trees,stats['signs'],probe),mass)
    plan.update(graph=freeze(trees[evals['best']]),forecast=evals,
                synthetic=digest(probe.astype('i1').tobytes()),fallback=None)
    cost['select'] = since(start)
    return plan,cost


def assess(tape,panel,g,k,n):
    t = now()
    x,y,h = prefix(tape,n)
    q = goals(g)
    truth = np.asarray(labels(g,k,q))
    check(labels(g,k,x)==y and panel[str(n)]['prefix']==h)
    result = dict(scores={},bound=None,truth=digest(canonical(truth.tolist())))
    bill = dict(host=since(t))
    for j in (16,32):
        if j<=n:
            t = now()
            graph = panel[str(j)]['graph']
            check(panel[str(j)]['prefix']==prefix(tape,j)[2])
            result['scores'][str(j)] = deploy(graph,x,y,q,truth)
            bill[f'apply{j}'] = since(t)
    current = panel[str(n)]
    if current['fallback'] is None:
        t = now()
        bank = current['stats']
        z = terminals(current['support'],bank['signs'],np.array(q))
        value = score(z,bank['masses'])
        selected = current['forecast']['best']
        check(np.array_equal(z[selected],np.asarray(result['scores'][str(n)]['answers'])[:,-1]))
        value.update(chosen=selected,exact_value=value['utility'][selected],
                     best_graph=value['utility'][value['best']])
        # A missing reference behavior would invalidate the claimed posterior support.
        check(np.any(np.all(z==truth[:,-1],axis=1)))
        result['bound'] = value
        bill['diagnosis'] = since(t)
    return result,bill


def run(root,mode,design,lo=0,hi=16):
    check(mode in ('fit','16','32') and design in DESIGNS and 0<=lo<hi<=16)
    code = fingerprint()
    check(load(root/design/'key')==code)
    for name in ('capture/support.py','capture/support.md'):
        code[name] = digest(Path(name).read_bytes())
    if mode=='fit':
        from .search import support
    else:
        check(load(root/'support'/'fit'/design/'key')==code)
    folder = root/'support'/mode/design
    folder.mkdir(exist_ok=True,parents=True)
    commit_once(folder/'key',canonical(code))
    for g in range(lo,hi):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            tape,base = load(root/design/name)
            if mode=='fit':
                result,bill = {},{}
                for n in ('16','32'):
                    x,y,_ = prefix(tape,int(n))
                    result[n],bill[n] = fit(x,y,tape['bank'][n],support)
                    if result[n]['fallback']:
                        bill[n]['fallback'] = base['search'+n]
            else:
                panel = load(root/'support'/'fit'/design/name)[0]
                result,bill = assess(tape,panel,g,k,int(mode))
            bill['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            commit_once(dest,canonical([result,bill]))
        print(design,mode,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:]))
