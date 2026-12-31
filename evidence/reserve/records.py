"""Immutable case archives for the reservation feasibility screen."""
import gzip
import json
from pathlib import Path
from council.records import pack,measure,HERE,canonical,commit_once,digest,require,eligible

ROOT = Path(__file__).resolve().parent
CACHE = HERE/'.cache'/'reserve'
NAMES = ('Keep','Recode','Route','Reserve','Fill')
FIRST = 388700


def cases(first=FIRST):
    return [(g,k) for g in range(first,first+8) for k in NAMES]


def path(stage):
    return ROOT/(stage+'.json.gz')


def read(stage,first=FIRST):
    rows = json.loads(gzip.decompress(path(stage).read_bytes()))
    require([(r['g'],r['k']) for r in rows]==cases(first),'membership')
    return {(r['g'],r['k']):r for r in rows}


def archive(stage,task,stop=0,first=FIRST):
    if path(stage).exists():
        read(stage,first)
        return
    rows = []
    for g,k in cases(first):
        p = CACHE/stage/f'{g}-{k}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(task(g,k)))
        item = json.loads(p.read_bytes())
        require((item['g'],item['k'])==(g,k),'case')
        rows.append(item)
        if len(rows)%10==0:
            print(stage,len(rows),flush=True)
        if len(rows)==stop:
            return
    commit_once(path(stage),pack(rows))
