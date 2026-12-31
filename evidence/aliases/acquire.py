"""One atomic buyer episode per arm/setup. Persist queries and CPU costs."""
import gzip
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import process_time, monotonic
import sys

from . import host, simple, pooled
from work.route import HERE, commit_once, digest, require, canonical

ROOT = Path(__file__).parent
CACHE = HERE/'.cache'/'aliases'
BUYERS = {'fixed':simple.fixed,'committee':simple.active,'pooled':pooled.probe}


def measure(fn,*args):
    t,w = process_time(),monotonic()
    v = fn(*args)
    return v,dict(cpu=process_time()-t,wall=monotonic()-w,kib=getrusage(RUSAGE_SELF).ru_maxrss)


def episode(solver,ask):
    x,y = [],[]
    def metered(word):
        x.append(json.loads(canonical(word)))
        y.append(ask(word))
        return y[-1]
    data = solver(metered)
    require(len(x)==32 and x[:2]==host.OPEN and x==data['x'] and y==data['y'],'port')
    data['prices'] = {str(n):host.charges(x[:n]) for n in (16,32)}
    data['hash'] = digest(canonical([x,y]))
    return data


def ids():
    for g in range(96100,96108):
        for k in host.KINDS:
            yield g,k


def job(buyer,g,k):
    record,cost = measure(episode,BUYERS[buyer],host.port(host.source(g,k),g))
    return dict(g=g,k=k,buyer=buyer,data=record,cost=cost)


def path(stage,buyer,g,k):
    p = CACHE/stage/buyer
    p.mkdir(parents=True,exist_ok=True)
    return p/f'{g}-{k}.json'


def restart(stage,buyer,fn,ordinary=None,limit=None):
    rows = []
    fresh = 0
    for g,k in ids():
        p = path(stage,buyer,g,k)
        if not p.exists():
            commit_once(p,canonical(fn(buyer,g,k)))
            fresh += 1
        row = json.loads(p.read_bytes())
        require([row[q] for q in ('g','k','buyer')]==[g,k,buyer],'bad work unit')
        rows.append(row)
        if len(rows)%5==0:
            print(stage,buyer,g,fresh,flush=True)
        if limit and len(rows)==limit:
            return
    if ordinary:
        ordinary(rows)
    commit_once(ROOT/f'{stage}-{buyer}.json.gz',gzip.compress(canonical(rows),compresslevel=9,mtime=0))


def read(stage,buyer):
    return json.loads(gzip.decompress((ROOT/f'{stage}-{buyer}.json.gz').read_bytes()))


if __name__=='__main__':
    restart('tapes',sys.argv[1],job,limit=int(sys.argv[2]) if len(sys.argv)>2 else None)
