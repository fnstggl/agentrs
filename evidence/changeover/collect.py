"""Save every legal paid case before any solver fit."""
import json
import gzip
from pathlib import Path
from time import process_time,monotonic
from resource import getrusage,RUSAGE_SELF
import sys
from . import host,design
from work.route import HERE,canonical,commit_once,digest,require

ROOT = Path(__file__).parent
CACHE = HERE/'.cache'/'changeover'


def measure(fn,*args):
    t,w = process_time(),monotonic()
    out = fn(*args)
    return out,dict(cpu=process_time()-t,wall=monotonic()-w,kib=getrusage(RUSAGE_SELF).ru_maxrss)


def cases():
    for g in range(102300,102308):
        for k in host.LAWS:
            yield g,k


def buy(g,k,policy):
    x,y = [],[]
    port = host.sensor(g,host.world(g,k))
    def ask(w):
        x.append(w.copy())
        y.append(port(w))
        return y[-1]
    data,charge = measure(policy,ask)
    require(x==data['x'] and y==data['y'] and len(x)==len(y)==32,'tape mismatch')
    prices = {str(n):host.costs(x[:n]) for n in (16,32)}
    return dict(g=g,k=k,data=data,cost=charge,prices=prices,sha=digest(canonical([x,y])))


def archive(stage,buyer,fn,limit=0):
    rows = []
    for g,k in cases():
        p = CACHE/stage/buyer/f'{g}-{k}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(fn(g,k)))
        r = json.loads(p.read_bytes())
        require([r['g'],r['k']]==[g,k],'membership')
        rows.append(r)
        if len(rows)%10==0:
            print(stage,buyer,g,flush=True)
        if len(rows)==limit:
            return
    commit_once(ROOT/f'{stage}-{buyer}.json.gz',gzip.compress(canonical(rows),compresslevel=9,mtime=0))


def read(stage,buyer):
    rows = json.loads(gzip.decompress((ROOT/f'{stage}-{buyer}.json.gz').read_bytes()))
    require([(r['g'],r['k']) for r in rows]==list(cases()),'missing or duplicate')
    return {(r['g'],r['k']):r for r in rows}


def run(name,limit):
    designfile = ROOT/f'{name}.json'
    if name in ('balanced','variance'):
        if not designfile.exists():
            (x,bill),charge = measure(getattr(design,name))
            commit_once(designfile,canonical(dict(x=x,bill=bill,cost=charge))+b'\n')
        w = json.loads(designfile.read_bytes())['x']
        def policy(ask):
            return dict(x=w,y=list(map(ask,w)),events=[],work=dict(precomputed=len(w)))
    elif name=='active':
        from .active import probe as policy
    elif name=='hub':
        from .hub import probe as policy
    else:
        raise ValueError('buyer')
    archive('tapes',name,lambda g,k:buy(g,k,policy),limit)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
