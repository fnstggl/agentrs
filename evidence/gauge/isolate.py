"""Re-run a single selector history under a new process high-water mark."""
import json,sys
from . import rank
from .records import CACHE,canonical,digest,require,path,pack,commit_once

ARCHIVE=rank.STORE
BASE=CACHE/'isolated'


def verify(g):
    a=json.loads((ARCHIVE/f'{g}.json').read_bytes())
    b=json.loads((BASE/f'{g}.json').read_bytes())
    def clean(v):
        return {m:{k:o for k,o in t.items() if k!='cost'} for m,t in v['methods'].items()}
    require(clean(a)==clean(b) and a['group']==b['group']==g,'isolated outcomes')
    def cost(z):
        rows=[z['load']]+[q['cost'] for q in z['methods'].values()]
        return dict(cpu=sum(v['cpu'] for v in rows),kib=max(v['kib'] for v in rows),
                    wall=sum(v['wall'] for v in rows))
    return dict(g=g,steps=digest(canonical(clean(b))),original=cost(a),single=cost(b))


if __name__=='__main__':
    if len(sys.argv)>1:
        g=int(sys.argv[1])
        rank.STORE=BASE
        rank.run(g)
        print(verify(g),flush=True)
    else:
        rows=[verify(g) for g in range(8)]
        commit_once(path('isolated'),pack(rows))
        print([q['single']['kib'] for q in rows])
