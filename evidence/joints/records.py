"""Per-installation checkpoints and immutable compressed public measurements."""
import gzip
import json
from pathlib import Path
from work.route import HERE, require, digest, canonical, commit_once
from changeover.collect import measure

ROOT = Path(__file__).resolve().parent
CACHE = HERE/'.cache'/'joints'
NAMES = ('Plain','Reverse','Rewire','Mesh','Stop')
BUYERS = ('blind','coverage','info','challenge')


def cases(first=340200):
    return [(g,k) for g in range(first,first+8) for k in NAMES]


def path(stage):
    return ROOT/(stage+'.json.gz')


def pack(data):
    return gzip.compress(canonical(data),compresslevel=9,mtime=0)


def read(stage, first=340200):
    rows = json.loads(gzip.decompress(path(stage).read_bytes()))
    require([(r['g'],r['k']) for r in rows]==cases(first),'membership')
    return {(r['g'],r['k']):r for r in rows}


def archive(stage, task, stop=0, first=340200):
    rows = []
    for g,k in cases(first):
        p = CACHE/stage/f'{g}-{k}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(task(g,k)))
        r = json.loads(p.read_bytes())
        require((r['g'],r['k'])==(g,k),'checkpoint identity')
        rows.append(r)
        if len(rows)%10==0:
            print(stage,len(rows),flush=True)
        if stop==len(rows):
            return
    commit_once(path(stage),pack(rows))


def eligible(cost):
    return cost['cpu']<=10 and cost['kib']<=512*1024


def setup(tag, fn):
    (obj, detail), cost = measure(fn)
    p = CACHE/tag
    p.mkdir(parents=True,exist_ok=True)
    # Each new process really incurs setup, including after an interruption.
    if not path(tag).exists():
        charge = p/f'setup-{len(list(p.glob("setup-*.json")))}.json'
        commit_once(charge,canonical(dict(detail=detail,cost=cost)))
    return obj


def receipt(tag):
    records = [json.loads(p.read_bytes()) for p in sorted((CACHE/tag).glob('setup-*.json'))]
    require(records and all(r['detail']==records[0]['detail'] for r in records),'setup mismatch')
    commit_once(ROOT/f'{tag}-setup.json',canonical(records)+b'\n')
