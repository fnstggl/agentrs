"""New evidence can re-open a rejected explanation. Diagnostic only."""
from pathlib import Path
import resource,sys
import numpy as np
from work.route import canonical,commit_once,digest
from rollup.practice import now,since
from lab.patch_flow import LINEAR,ROUTE,build,results,check
from lab.receiver_probe import charges
from .review.solver import Posterior
from .mass import draw,fingerprint
from .retain import weights,costs,offer,graph
from .screen import load,KINDS,goals,answers
from .deploy import judge


def generate(x,y,w):
    t = now()
    h = Posterior()
    for a,v in zip(x,y,strict=True):
        h.append(a,v)
    info = dict(prefix=digest(canonical([x,y])),normalized=digest(canonical(h.data)))
    if h.route or all(not z for _,z in h.data):
        a = ROUTE if h.route else LINEAR
        return dict(info,top=[a],plain=[a],random=[a]),since(t)
    samples,distance,bill = draw(3,h.data,2048,19096350)
    kept = offer(samples,costs(distance,w))
    random = offer(samples,np.arange(len(samples)))
    info.update(top=[r[1] for r in kept['pool']],plain=[graph(v) for v in kept['plain_codes']],
                random=[graph(v) for v in random['plain_codes']],counter=bill,
                models=fingerprint(samples),distances=fingerprint(distance))
    return info,since(t)


def replay(x,y,j):
    i = next(i for i in range(2,16) if len(x[i])==len(x[j]))
    return x[i],y[i]


def first(m,x,y):
    z = results(build(m).dump(),x)^(1-y[0])
    errors = np.flatnonzero(z!=y)
    return int(errors[0]+1) if len(errors) else 0


def open_pool(pool,x,y):
    failures = [first(m,x,y) for m in pool]
    check(all(i==0 or i>16 for i in failures))
    return (failures.index(0) if 0 in failures else None),failures


def measure(model,x,y,q,truth):
    t = now()
    raw = build(model).dump()
    score = judge(raw,x,y,q,truth,np.zeros(256,dtype=bool))
    score['model'] = model
    return score,since(t)


def trial(tape,locked,g,k,w):
    x,y = tape['x'],tape['y']
    check(len(x)==32 and answers(g,k,x)==y)
    q = goals(g)
    truth = np.asarray(answers(g,k,q))
    early,duration = generate(x[:16],y[:16],w)
    check(early['top']==[v for _,v in locked['live-16']['pool']])
    fixed = early['top'][0]
    result = dict(original=early,first=first(fixed,x,y),bill=tape['bill'],
                  goal=digest(canonical(truth.tolist())),arms={},late={})
    times = dict(early=duration)
    for n in (24,32):
        a,c = x[:n],y[:n]
        replayed = [replay(x,y,j) for j in range(16,n)]
        rx = x[:16]+[u for u,v in replayed]
        ry = y[:16]+[v for u,v in replayed]
        neutral = x[:16]+[[v&~1 for v in block] for block in x[16:n]]
        check(charges(a)==charges(rx)==charges(neutral))
        key = str(n)
        record = dict(replay=digest(canonical([rx,ry])),withheld=digest(canonical(neutral)),
                      charges=charges(a),new={},state={},scores={})
        result['arms'][key] = record
        clocks = {}
        times[key] = clocks
        models = dict(frozen=fixed)
        for name,u,v in [('cold',a,c),('old',rx,ry),('none',x[:16],y[:16])]:
            rec,clocks[name] = generate(u,v,w)
            record['new'][name] = rec
            models[name] = rec['top'][0]
        if n==32:
            check(record['new']['cold']['top']==[v for _,v in locked['live-32']['pool']])
        for mode in ('top','plain','random'):
            t = now()
            where,errors = open_pool(early[mode],a,c)
            clocks['retain-'+mode] = since(t)
            record['state'][mode] = dict(errors=errors,take=where)
            models['rescue-'+mode] = early[mode][where] if where is not None else fixed
        if record['state']['top']['take'] is None:
            rec,clocks['reopen'] = generate(a,c,w)
            check(rec==record['new']['cold'])
            models['reopen'] = rec['top'][0]
        else:
            models['reopen'] = models['rescue-top']
        for name,m in models.items():
            u,v = (rx,ry) if name=='old' else (x[:16],y[:16]) if name=='none' else (a,c)
            record['scores'][name],clocks['grade-'+name] = measure(m,u,v,q,truth)
    times['late'] = {}
    for j in range(24,32):
        key = str(j+1)
        u,v = x.copy(),y.copy()
        u[j],v[j] = replay(x,y,j)
        check(charges(u)==charges(x))
        new,duration = generate(u,v,w)
        s,grade = measure(new['top'][0],u,v,q,truth)
        result['late'][key] = dict(updated=new,change=x[j]!=u[j],score=s)
        times['late'][key] = dict(select=duration,grade=grade)
    return result,times


def run(root):
    base = root/'late'
    base.mkdir(exist_ok=True)
    src = root/'pool'/'seek'
    w = weights(root)['live']
    ticket = load(src/'key')
    check(ticket['weights']['live']==w)
    check(all(digest(Path(p).read_bytes())==v for p,v in ticket['files'].items()))
    lock = dict(input=ticket,code={p:digest(Path(p).read_bytes()) for p in ('receiver/late.py','receiver/late.md')})
    commit_once(base/'key',canonical(lock))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            if (base/name).exists():
                continue
            t = now()
            tape = load(root/'buy'/'seek'/name)[0]['tape']
            record,bill = trial(tape,load(src/name)[0]['choices'],g,k,w)
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(base/name,canonical([record,bill]))
        print(g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
