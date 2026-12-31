"""Record each group/law once. Results are immutable inside one run."""
import gzip
import json
import sys
from pathlib import Path
from . import host,design
from changeover.collect import measure
from work.route import HERE,canonical,digest,commit_once,require

CACHE = HERE/'.cache'/'allot'
ROOT = Path(__file__).resolve().parent


def cases():
    for g in range(197100,197108):
        for k in host.LAWS:
            yield g,k


def archive(stage,buyer,fn,stop=0):
    folder = CACHE/stage/buyer
    folder.mkdir(parents=True,exist_ok=True)
    rows = []
    for g,k in cases():
        p = folder/f'{g}-{k}.json'
        if not p.exists():
            record = fn(g,k)
            commit_once(p,canonical(record))
        r = json.loads(p.read_bytes())
        require((r['g'],r['k'])==(g,k),'wrong unit')
        rows.append(r)
        if len(rows)%10==0:
            print(stage,buyer,len(rows),flush=True)
        if len(rows)==stop:
            return
    body = gzip.compress(canonical(rows),compresslevel=9,mtime=0)
    commit_once(ROOT/f'{stage}-{buyer}.json.gz',body)


def read(stage,buyer):
    rows = json.loads(gzip.decompress((ROOT/f'{stage}-{buyer}.json.gz').read_bytes()))
    require([(r['g'],r['k']) for r in rows]==list(cases()),'membership')
    return {(r['g'],r['k']):r for r in rows}


def collect(g,k,policy):
    x,y = [],[]
    port = host.service(g,k)
    def ask(pair):
        answer = port(pair)
        x.append([row.copy() for row in pair])
        y.append(answer)
        return answer
    log,cost = measure(policy,ask)
    require(len(x)==32 and (log['x'],log['y'])==(x,y),'purchases')
    return dict(g=g,k=k,data=log,cost=cost,sha=digest(canonical([x,y])),
                purchases={str(n):host.costs(x[:n]) for n in (16,32)})


def run(name,stop=0):
    if name=='challenge':
        from .challenge import probe
    else:
        def probe(port):
            x = design.schedule(name)
            return dict(x=x,y=[port(t) for t in x],events=[],work=dict(submitted=len(x)))
    archive('tapes',name,lambda g,k:collect(g,k,probe),stop)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
