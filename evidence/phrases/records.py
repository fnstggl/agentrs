"""Durable per-meter checkpoints and identical ordered replay."""
import gzip
import json
from pathlib import Path
from council.records import HERE,canonical,digest,require,commit_once,pack,measure,eligible

ROOT = Path(__file__).resolve().parent
CACHE = HERE/'.cache'/'phrases'
FIRST = 438800
LAWS = ('Line','Flip','Key','Optimal','Suffix')


def keys(first=FIRST):
    return [(g,k) for g in range(first,first+8) for k in LAWS]


def path(stage):
    return ROOT/(stage+'.json.gz')


def read(stage,first=FIRST):
    data = json.loads(gzip.decompress(path(stage).read_bytes()))
    require([(v['g'],v['k']) for v in data]==keys(first),'membership')
    return {(r['g'],r['k']):r for r in data}


def archive(stage,task,stop=0,first=FIRST):
    if path(stage).exists():
        read(stage,first)
        return
    data = []
    for g,k in keys(first):
        p = CACHE/stage/f'{g}-{k}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(task(g,k)))
        v = json.loads(p.read_bytes())
        require((v['g'],v['k'])==(g,k),'case')
        data.append(v)
        if len(data)==stop:
            return
        if len(data)%10==0:
            print(stage,len(data),flush=True)
    commit_once(path(stage),pack(data))
