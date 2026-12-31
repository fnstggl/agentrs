"""Immutable unit saves. Use the existing D09 billing and compression."""
from pathlib import Path
from joints.records import pack, measure
from work.route import HERE, canonical, commit_once, digest, require
import json
import gzip

ROOT = Path(__file__).resolve().parent
CACHE = HERE/'.cache'/'telemetry'
NAMES = ('Plain','Reverse','Rewire','Adjacent','Posted')
BUYERS = ('blind','cover','mixed','rival')


def cases(first=360500):
    return [(g,k) for g in range(first,first+8) for k in NAMES]


def path(stage):
    return ROOT/(stage+'.json.gz')


def read(stage, first=360500):
    rows = json.loads(gzip.decompress(path(stage).read_bytes()))
    require([(r['g'],r['k']) for r in rows]==cases(first),'wrong membership')
    return {(r['g'],r['k']):r for r in rows}


def archive(stage, task, stop=0, first=360500):
    if path(stage).exists():
        read(stage,first)
        return
    rows = []
    for g,k in cases(first):
        p = CACHE/stage/f'{g}-{k}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(task(g,k)))
        r = json.loads(p.read_bytes())
        require((r['g'],r['k'])==(g,k),'identity')
        rows.append(r)
        if len(rows)%10==0:
            print(stage,len(rows),flush=True)
        if stop==len(rows):
            return
    commit_once(path(stage),pack(rows))


def eligible(cost, cap=5):
    return cost['cpu']<=cap and cost['kib']<=512*1024
