"""One coverage acquisition per fresh case. No solver receives an identity."""
from pathlib import Path
import json,resource,sys,time
from lab.graph import check
from work.route import canonical,commit_once,digest
from .host import KINDS
from .pilot import buy,lock,judge,read
from .rival import freeze
from .archive import cases

ROOT = Path('work/.cache/runoff/writer')
IX = [(i,k,'coverage') for i in range(83100,83116) for k in KINDS]


def extract(folder=ROOT):
    for i,ix in enumerate(IX):
        yield i,ix,read(folder,i,'paid',ix)
    n = len(IX)
    for a,_,_ in cases():
        if a['ix'][-1]=='coverage':
            yield n,tuple(a['ix']),a['data']
            n += 1
    check(n==120)


def put(dest,ix,result,start,clock):
    record = dict(ix=ix,data=result,sha=digest(canonical(result)),cpu=time.process_time()-start,
                  wall=time.monotonic()-clock,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    commit_once(dest,canonical(record)+b'\n')


def run(action,ids,folder=ROOT):
    folder.mkdir(exist_ok=True,parents=True)
    check(action in ('paid','local','16','32','cold','full'))
    for i in ids:
        ix = IX[i]
        dest = folder/f'{i:03}.{action}'
        if dest.exists():
            read(folder,i,action,ix)
            continue
        start,clock = time.process_time(),time.monotonic()
        if action=='paid':
            result = buy(*ix)
        else:
            tape = read(folder,i,'paid',ix)
            if action=='local':
                result = lock(tape)
            elif action in ('16','32'):
                n = int(action)
                chosen,timing = freeze(tape['x'][:n],tape['y'][:n])
                result = dict(chosen=chosen,timing=timing)
            else:
                if action=='cold':
                    models = read(folder,i,'local',ix)
                else:
                    models = {h:read(folder,i,h,ix)['chosen'] for h in ('16','32')}
                result = judge(*ix[:2],tape,models)
        put(dest,ix,result,start,clock)
        if i%20<4:
            print(action,i,time.process_time(),flush=True)


if __name__=='__main__':
    ids = range(*map(int,sys.argv[2:])) if len(sys.argv)>2 else range(len(IX))
    run(sys.argv[1],ids)
