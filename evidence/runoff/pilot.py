"""Write immutable public tapes, separate search locks and independently refitted deployments."""
from pathlib import Path
import json,sys,resource,time
import numpy as np
from lab.runoff import build,feature,fit,quality,check
from work.route import canonical,digest,commit_once
from .host import KINDS,port,source,charges,detail,goals
from .local import acquire,search,library,responses

BUYERS = ('uniform','coverage','variance')


def units():
    for g in range(82100,82108):
        for p in BUYERS:
            for k in KINDS:
                yield g,k,p


def buy(g,k,p):
    x,y,logs = acquire(port(source(g,k),g),p)
    check(len(x)==len(y)==32)
    return dict(x=x,y=y,events=logs,bill=charges(x))


def lock(tape):
    x,y = tape['x'],tape['y']
    data = {}
    for n in (16,32):
        models,bill = search(x[:n],y[:n])
        programs = {tag:digest(build(*m).dump().encode()) for tag,m in models.items()}
        data[str(n)] = dict(models=models,bill=bill,sha=programs,prefix=digest(canonical([x[:n],y[:n]])))
    return data


def judge(g,k,tape,chosen):
    x,y = tape['x'],tape['y']
    spec = source(g,k)
    q = goals(g)
    ref = spec[:3] if k in KINDS[3:] else [k,[],[]]
    mean = np.array([detail(spec,w)[1] for w in q])
    tables = library(x+q)
    features = {}
    output = dict(truth=digest(canonical(mean.tolist())),steps={})
    for h in (16,32):
        saved = chosen[str(h)]
        check(digest(canonical([x[:h],y[:h]]))==saved['prefix'])
        rows = {}
        for tag,model in list(saved['models'].items())+[('oracle',ref)]:
            raw = build(*model).dump()
            sha = digest(raw.encode())
            if tag!='oracle':
                check(sha==saved['sha'][tag])
            if sha not in features:
                z = feature(raw,x+q)
                check(np.array_equal(z[:32],feature(raw,x,True)))
                if tag!='oracle':
                    check(np.array_equal(z,responses(tables,[model])[0]))
                features[sha] = z
            z = features[sha]
            row = dict(sha=sha,size=len(raw),counts=digest(canonical(z.tolist())),fits={})
            for n in ([16,32] if h==16 else [32]):
                gain = fit(z[:n],y[:n])
                a = gain*z
                row['fits'][str(n)] = dict(gain=gain,delta=abs(gain-spec[-1]),
                    score=quality(a[32:],mean),seen=quality(a[:n],y[:n]),
                    predictions=digest(canonical(a[32:].tolist())))
            rows[tag] = row
        output['steps'][str(h)] = rows
    return output


def read(root,i,phase,ix):
    row = json.loads((root/f'{i:03}.{phase}').read_bytes())
    check(list(ix)==row['ix'] and row['sha']==digest(canonical(row['data'])))
    return row['data']


def main():
    phase = sys.argv[1]
    root = Path(sys.argv[2])
    root.mkdir(exist_ok=True)
    seq = list(units())
    ids = range(*map(int,sys.argv[3:])) if len(sys.argv)>3 else range(len(seq))
    check(phase in ('buy','lock','grade'))
    for i in ids:
        ix = seq[i]
        dest = root/f'{i:03}.{phase}'
        if dest.exists():
            read(root,i,phase,ix)
            continue
        start,clock = time.process_time(),time.monotonic()
        if phase=='buy':
            data = buy(*ix)
        else:
            tape = read(root,i,'buy',ix)
            if phase=='lock':
                data = lock(tape)
            else:
                data = judge(*ix[:2],tape,read(root,i,'lock',ix))
        row = dict(ix=ix,sha=digest(canonical(data)),data=data,cpu=time.process_time()-start,
                   wall=time.monotonic()-clock,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        commit_once(dest,canonical(row)+b'\n')
        if (i+1)%15==0 or i==ids[-1]:
            print(phase,i+1,time.process_time(),flush=True)


if __name__=='__main__':
    main()
