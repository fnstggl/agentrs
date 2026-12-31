"""Replay the independent profile and posterior competitor on locked purchases."""
import json,resource,sys,time
from pathlib import Path
from work.route import canonical,commit_once,digest
from lab.runoff import build,check
from prefill.select_data import run,read
from .archive import cases
from .pilot import judge,units
from .review.envelope import solve_with_stats

BASE = Path(__file__).parent
HOME = BASE/'pooled'


def entries():
    for a,_,_ in cases():
        yield a['ix'],a['data']
    for row in json.loads((BASE/'review/flood_tapes.json').read_bytes()):
        yield [row['key'],row['kind'],'flood'],row['record']


def paths():
    for j in range(160):
        for h in (16,32,0):
            yield f'{j:03}.{h}'


def freeze(x,y):
    start = time.process_time()
    model,work = solve_with_stats(x,y)
    best = min(range(4),key=work['profile_sse'].__getitem__)
    models = dict(profile=work['profile_minima'][best],posterior=model)
    # Both orientations run identical mass code with a signed cold gain.
    models = {k:['Keep',[],[]] if m[0]=='Flip' else m for k,m in models.items()}
    row = dict(models=models,prefix=digest(canonical([x,y])),
               sha={k:digest(build(*m).dump().encode()) for k,m in models.items()})
    times = {k:work.pop(k) for k in ('cpu_ns','enumeration_cpu_ns')}
    row['bill'] = work
    return row,dict(times,cpu=time.process_time()-start)


def validated(row,ix):
    check(row['ix']==ix and row['sha']==digest(canonical(row['data'])))
    return row['data']


def outcomes():
    data = read(HOME,paths)
    for j,(ix,tape) in enumerate(entries()):
        rows = [data[f'{j:03}.{h}'] for h in (16,32,0)]
        for h,r in zip((16,32,0),rows):
            v = validated(r,ix)
            if h:
                check(v['prefix']==digest(canonical([tape['x'][:h],tape['y'][:h]])))
        yield ix,tape,rows


def main(action,root,*args):
    if action in ('pack','unpack','match'):
        return run(action,root,HOME,paths)
    check(action in ('lock','grade'))
    root.mkdir(exist_ok=True,parents=True)
    items = list(entries())
    check(len(items)==160 and [tuple(i) for i,_ in items[:120]]==list(units()))
    for j in range(*map(int,args)) if args else range(len(items)):
        ix,tape = items[j]
        for h in ((16,32) if action=='lock' else (0,)):
            path = root/f'{j:03}.{h}'
            if path.exists():
                validated(json.loads(path.read_bytes()),ix)
                continue
            start,clock = time.process_time(),time.monotonic()
            if h:
                result,bill = freeze(tape['x'][:h],tape['y'][:h])
            else:
                choice = {str(n):validated(json.loads((root/f'{j:03}.{n}').read_bytes()),ix) for n in (16,32)}
                result,bill = judge(*ix[:2],tape,choice),{}
            rec = dict(ix=ix,data=result,sha=digest(canonical(result)),timing=bill,
                       cpu=time.process_time()-start,wall=time.monotonic()-clock,
                       peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(path,canonical(rec)+b'\n')
        if j%10<4 or j>=156:
            print(action,j,round(time.process_time(),2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]),*sys.argv[3:])
