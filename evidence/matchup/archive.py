"""Archive existing complete development records without re-executing jobs."""
import base64
import json
import lzma
from pathlib import Path
import sys
from lab.graph import check
from work.route import commit_once,canonical
from .experience import HISTORIES
from .host import KINDS

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'


def send(label,h,paths):
    items=[json.loads(p.read_bytes()) for p in paths]
    if label=='training':
        check([(a['history'],a['size']) for a in items]==[(h,n) for n in (100,1000,10000)])
    else:
        check([(r['group'],r['kind']) for r in items]==[
                 (g,k) for g in range(100+4*h,104+4*h) for k in KINDS])
    data=b''.join(canonical(v)+b'\n' for v in items)
    commit_once(ROOT/f'{label}-{h}.xz.b64',base64.b64encode(lzma.compress(data))+b'\n')


def read(label,h):
    raw=(ROOT/f'{label}-{h}.xz.b64').read_bytes()
    payload=lzma.decompress(base64.b64decode(raw.strip(),validate=True))
    return list(map(json.loads,payload.splitlines()))


if __name__=='__main__':
    for label in sys.argv[1:]:
        check(label in ('training','rivals','held'))
        for h in HISTORIES:
            if label=='training':
                paths=[TMP/f'learn-{h}-{n}.json' for n in (100,1000,10000)]
            else:
                paths=[TMP/f'{label}-{g}-{k}.json' for g in range(100+4*h,104+4*h) for k in KINDS]
            send(label,h,paths)
            print(label,h,flush=True)
