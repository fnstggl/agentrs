"""Repeat the two screens using public experimental randomness fixed across all hosts."""
import json,resource,sys,time
from pathlib import Path
from work.route import canonical,digest,commit_once
from prefill.select_data import run as archive,read
from lab.graph import check
from spacing import pilot as width,solve as width_solver
from . import pilot as ink,solve as ink_solver
from .archive import listing

HOME = Path(__file__).parent
CONFIG = dict(spacing=(width,width_solver.purchases,width.font,61600),
              coating=(ink,ink_solver.acquire,ink.source,71600))


def public(fn,buy,search,ask,policy):
    # No source index, host module, kind or goal in scope as an input.
    x,y,events = buy(fn,ask,policy,5791)
    plans,stats = {},{}
    for n in (16,32):
        plans[str(n)],stats[str(n)] = search(fn,[w.copy() for w in x[:n]],y[:n],990447001+n)
    return dict(x=x,y=y,buy=events,plans=plans,checks=stats)


def units(family):
    module,_,_,first = CONFIG[family]
    for g in range(first,first+8):
        for p in module.POLICIES:
            for k in module.KINDS:
                yield g,k,p


def collect(fn,family,g,k,p):
    module,buy,source,_ = CONFIG[family]
    raw = public(fn,buy,module.search,module.port(source(g,k)),p)
    return dict(key=g,kind=k,policy=p,bill=module.charges(raw['x']),**raw)


def reconstruct(fn,family,row):
    cursor = 0
    def ask(line):
        nonlocal cursor
        check(cursor<32 and row['x'][cursor]==line)
        cursor += 1
        return row['y'][cursor-1]
    module,buy,_,_ = CONFIG[family]
    result = public(fn,buy,module.search,ask,row['policy'])
    check(cursor==32 and all(canonical(row[k])==canonical(v) for k,v in result.items()))


def location(family):
    check(family in CONFIG)
    return HOME/('isolated_'+family)


def pairs(family):
    data = read(location(family),listing)
    for i,ix in enumerate(units(family)):
        batch = []
        for phase in ('infer','assess'):
            row = data[f'{i:03}.{phase}']
            check(row['ix']==list(ix) and row['sha']==digest(canonical(row['record'])))
            batch.append(row)
        yield batch


def load(f,ix):
    stored = json.loads(f.read_bytes())
    check(stored['ix']==list(ix) and stored['sha']==digest(canonical(stored['record'])))
    return stored['record']


def main(family,cmd,directory,*args):
    root = Path(directory)
    module = CONFIG[family][0]
    if cmd in ('pack','unpack'):
        return archive(cmd,root,location(family),listing)
    if cmd=='replay':
        keys = []
        t = time.process_time()
        fn = module.library(directory)
        for a,b in reversed(list(pairs(family))):
            reconstruct(fn,family,a['record'])
            check(digest(canonical(module.assess(a['record'])))==b['sha'])
            keys.append([a['sha'],b['sha']])
        print(canonical(dict(count=len(keys),reverse=digest(canonical(keys)))).decode())
        print(time.process_time()-t,file=sys.stderr)
        return
    check(cmd in ('infer','assess'))
    root.mkdir(exist_ok=True)
    fn = module.library(args[0]) if cmd=='infer' else None
    limit = int(args[1]) if len(args)>1 else 120
    for i,ix in enumerate(units(family)):
        if i==limit:
            break
        path = root/f'{i:03}.{cmd}'
        if path.exists():
            load(path,ix)
            continue
        t = module.tick()
        if cmd=='assess':
            result = module.assess(load(root/f'{i:03}.infer',ix))
        else:
            result = collect(fn,family,*ix)
        out = dict(ix=ix,record=result,sha=digest(canonical(result)),time=(module.tick()-t).tolist(),
                   peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        commit_once(path,canonical(out)+b'\n')
        if (i+1)%30==0 or i+1==limit:
            print(family,cmd,i+1,time.process_time(),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
