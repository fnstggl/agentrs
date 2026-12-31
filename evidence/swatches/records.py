"""One immutable measurement per group and rule. Resume from local unit locks."""
import gzip,json
from pathlib import Path
from council.records import HERE,eligible,pack,canonical,digest,commit_once,require,measure
from gauge.solve import total

ROOT=Path(__file__).resolve().parent
CACHE=HERE/'.cache'/'swatches'
FIRST=825600
RULES=('Keep','Flip','Recode','Anchor','Consensus')
DESIGNS=('plain','deck','star','spread','chain','balanced','active')


def units(start=FIRST):
    return [(g,k) for g in range(start,start+8) for k in RULES]


def path(stage):
    return ROOT/(stage+'.json.gz')


def read(stage,start=FIRST):
    a=json.loads(gzip.decompress(path(stage).read_bytes()))
    require([(z['g'],z['k']) for z in a]==units(start),'membership')
    return {(r['g'],r['k']):r for r in a}


def archive(stage,fn,stop=0,start=FIRST):
    if path(stage).exists():
        read(stage,start)
        return
    out=[]
    for g,k in units(start):
        p=CACHE/stage/f'{g}-{k}.json'
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            commit_once(p,canonical(fn(g,k)))
        v=json.loads(p.read_bytes())
        require((v['g'],v['k'])==(g,k),'checkpoint')
        out.append(v)
        if len(out)==stop:
            return
        if len(out)%10==0:
            print(stage,len(out),flush=True)
    commit_once(path(stage),pack(out))
