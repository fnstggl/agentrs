"""Atomic case checkpoints. Never bill a checkpoint a second time."""
from pathlib import Path
import gzip
import json
from council.records import HERE, canonical, digest, commit_once, require, pack, measure, eligible

ROOT = Path(__file__).resolve().parent
CACHE = HERE/'.cache'/'pyramid'
FIRST = 412900
LAWS = ('Flat','Flip','Tap','Drop','Carry')


def keys(first=FIRST):
    return [(i,k) for i in range(first,first+8) for k in LAWS]


def path(stage):
    return ROOT/(stage+'.json.gz')


def read(stage,first=FIRST):
    rows = json.loads(gzip.decompress(path(stage).read_bytes()))
    require([(v['g'],v['k']) for v in rows]==keys(first),'membership')
    return {(r['g'],r['k']):r for r in rows}


def archive(stage,task,stop=0,first=FIRST):
    if path(stage).exists():
        read(stage,first)
        return
    rows = []
    for g,k in keys(first):
        p = CACHE/stage/f'{g}-{k}.json'
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():
            commit_once(p,canonical(task(g,k)))
        row = json.loads(p.read_bytes())
        require((row['g'],row['k'])==(g,k),'checkpoint identity')
        rows.append(row)
        if len(rows)==stop:
            return
        if len(rows)%10==0:
            print(stage,len(rows),flush=True)
    commit_once(path(stage),pack(rows))
