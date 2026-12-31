"""Keep the established unit charges and use distinct folders for this screen."""
from pathlib import Path
import gzip,json
from backlog.records import (HERE,measure,eligible,digest,canonical,total,require,
                             commit_once,pack)

FIRST=1046400
RULES=('Keep','Code','Direct','Yield','Dwell')
DESIGNS=('plain','pulse','pairs','mixed','rival','single')
ROOT=Path(__file__).resolve().parent
CACHE=HERE/'.cache'/'carousel'


def units():
    return [(g,k) for g in range(FIRST,FIRST+8)for k in RULES]


def path(name):
    return ROOT/(name+'.json.gz')


def read(name):
    rows=json.loads(gzip.decompress(path(name).read_bytes()))
    require([(v['g'],v['k']) for v in rows]==units(),'roster')
    return {(v['g'],v['k']):v for v in rows}


def archive(name,task,limit=0):
    if path(name).exists():
        read(name)
        return
    folder=CACHE/name
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,(g,k) in enumerate(units(),1):
        p=folder/f'{g}-{k}.json'
        if not p.exists():
            commit_once(p,canonical(task(g,k)))
        v=json.loads(p.read_bytes())
        require((v['g'],v['k'])==(g,k),'unit')
        rows.append(v)
        if i==limit:
            return
        if i%5==0:
            print(name,i,flush=True)
    commit_once(path(name),pack(rows))
