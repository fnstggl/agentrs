"""Checkpoint a buyer and its matched structural rivals. Never load raw host state in search."""
import json,sys,resource,time
from pathlib import Path
import numpy as np
from work.route import canonical,digest,commit_once
from lab.coating import check,build,counts,grade,fit,predict,design
from .host import KINDS,source,detail,goals,port,charges
from .solve import library,acquire,search,execute

POLICIES = ('uniform','pair','active')
ROOT = Path(__file__).parent


def infer(fn,key,kind,policy):
    x,y,buy = acquire(fn,port(source(key,kind)),policy,key)
    # Each solve and random tape depend only on its own prefix.
    plans = {}
    checks = {}
    for n in (16,32):
        plans[str(n)],checks[str(n)] = search(fn,x[:n],y[:n],750000+key*33+n)
    return dict(key=key,kind=kind,policy=policy,x=x,y=y,bill=charges(x),buy=buy,plans=plans,checks=checks)


def assess(row):
    q = goals(row['key'])
    x,y = row['x'],row['y']
    spec = source(row['key'],row['kind'])
    truth = [detail(spec,w)[1] for w in q]
    for w,v in zip(x,y):
        check(detail(spec,w)[1]==v)
    record = dict(target=digest(canonical(truth)),scores={})
    graphs = {}
    for t,caps in [('16',[16,32]),('32',[32])]:
        tags = {}
        for arm,model in list(row['plans'][t].items())+[('oracle',spec[:2])]:
            raw = build(*model).dump()
            sha = digest(raw.encode())
            if sha not in graphs:
                z = counts(raw,x+q)
                check(np.array_equal(z[:32],counts(raw,x,True)))
                if arm!='oracle':
                    check(np.array_equal(z,execute(model,x+q)))
                graphs[sha] = z
            z = graphs[sha]
            tags[arm] = dict(sha=sha,bytes=len(raw),fit={})
            for n in caps:
                coeff = fit(z[:n],y[:n])
                p = predict(z,coeff,1 if sum(y[:n])>=0 else -1)
                tags[arm]['fit'][str(n)] = dict(w=coeff.tolist(),rank=int(np.linalg.matrix_rank(design(z[:n]))),
                    pred=digest(canonical(p[32:].tolist())),bill=grade(p[:n],y[:n]),q=grade(p[32:],truth))
        record['scores'][t] = tags
    return record


def units():
    for g in range(71500,71508):
        for p in POLICIES:
            for kind in KINDS:
                yield g,kind,p


def tick():
    return np.array([time.process_time(),time.monotonic()])


def main():
    directory = Path(sys.argv[1])
    cmd = sys.argv[2]
    fn = library(sys.argv[3]) if cmd=='infer' else None
    check(cmd in ('infer','assess'))
    limit = int(sys.argv[4]) if cmd=='infer' and len(sys.argv)>4 else 120
    directory.mkdir(exist_ok=True)
    t0 = tick()
    for i,(g,k,p) in enumerate(units()):
        if i>=limit:
            break
        dest = directory/f'{i:03}.{cmd}'
        if dest.exists():
            parsed = json.loads(dest.read_bytes())
            check(parsed['ix']==[g,k,p] and parsed['sha']==digest(canonical(parsed['record'])))
            continue
        start = tick()
        if cmd=='infer':
            result = infer(fn,g,k,p)
        else:
            source = json.loads((directory/f'{i:03}.infer').read_bytes())
            check(source['ix']==[g,k,p] and source['sha']==digest(canonical(source['record'])))
            result = assess(source['record'])
        out = dict(ix=[g,k,p],record=result,sha=digest(canonical(result)),
                   time=(tick()-start).tolist(),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        commit_once(dest,canonical(out)+b'\n')
        if i%15==14 or i==limit-1:
            print(cmd,i+1,(tick()-t0).tolist(),flush=True)


if __name__=='__main__':
    main()
