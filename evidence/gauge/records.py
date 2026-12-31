"""Ordered evidence bundles for quantized monitor development."""
import gzip,json
from pathlib import Path
from council.records import HERE,eligible,pack,canonical,digest,commit_once,require,measure

ROOT=Path(__file__).resolve().parent
CACHE=HERE/'.cache'/'gauge'
FIRST=478100
LAWS=('Keep','Invert','Rewire','Filter','Flux')


def units(start=FIRST):
    return [(g,k) for g in range(start,start+8) for k in LAWS]


def path(stage):
    return ROOT/(stage+'.json.gz')


def read(stage,start=FIRST):
    v=json.loads(gzip.decompress(path(stage).read_bytes()))
    require([(z['g'],z['k']) for z in v]==units(start),'coverage')
    return {(z['g'],z['k']):z for z in v}


def archive(stage,fn,limit=None,start=FIRST):
    if path(stage).exists():
        read(stage,start)
        return
    rows=[]
    for g,k in units(start):
        loc=CACHE/stage/f'{g}-{k}.json'
        loc.parent.mkdir(parents=True,exist_ok=True)
        if not loc.exists():
            commit_once(loc,canonical(fn(g,k)))
        row=json.loads(loc.read_bytes())
        require((row['g'],row['k'])==(g,k),'checkpoint')
        rows.append(row)
        if len(rows)==limit:
            return
        if len(rows)%10==0:
            print(stage,len(rows),flush=True)
    commit_once(path(stage),pack(rows))
