"""Store one complete transaction per case. Checkpoint only in a private cache."""
import gzip
import json
from pathlib import Path
import sys
from work.route import HERE,require,digest,canonical,commit_once
from changeover.collect import measure
from . import host,interface

CACHE = HERE/'.cache'/'makespan'
ROOT = Path(__file__).resolve().parent


def cases():
    for g in range(481600,481608):
        for k in host.LAWS:
            yield g,k


def file(stage,buyer):
    return ROOT/f'{stage}-{buyer}.json.gz'


def archive(stage,buyer,fn,stop=0):
    rows = []
    for g,k in cases():
        p = CACHE/stage/buyer/f'{g}-{k}.json'
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            commit_once(p,canonical(fn(g,k)))
        t = json.loads(p.read_bytes())
        require((t['g'],t['k'])==(g,k),'unit')
        rows.append(t)
        if len(rows)%10==0:
            print(stage,buyer,len(rows),flush=True)
        if stop==len(rows):
            return
    commit_once(file(stage,buyer),gzip.compress(canonical(rows),compresslevel=9,mtime=0))


def read(stage,buyer):
    rows = json.loads(gzip.decompress(file(stage,buyer).read_bytes()))
    require([(t['g'],t['k']) for t in rows]==list(cases()),'membership')
    return {(r['g'],r['k']):r for r in rows}


def buy(g,k,policy):
    x,y = [],[]
    port = host.sensor(g,k)
    def ask(q):
        a = port(q)
        x.append(q.copy())
        y.append(a)
        return a
    out,cost = measure(policy,ask)
    interface.check(x,y)
    require(len(x)==32 and (x,y)==(out['x'],out['y']),'tape')
    return dict(g=g,k=k,cost=cost,data=out,sha=digest(canonical([x,y])),
                bill={str(n):interface.costs(x[:n]) for n in (1,2,4,8,16,32)})


def main(b,stop=0):
    if b in ('passive','coverage'):
        from .design import fixed
        def policy(ask):
            x = fixed(b)
            return dict(x=x,y=list(map(ask,x)),events=[],work=dict(probes=len(x)))
    elif b=='committee':
        from .committee import probe as policy
    elif b=='challenge':
        from .challenge import probe as policy
    else:
        raise ValueError('buyer')
    archive('tapes',b,lambda g,k:buy(g,k,policy),stop)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
