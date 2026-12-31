"""Archive the timing intervention separately from the primary caps."""
from pathlib import Path
import base64
import json
import lzma
import sys
from .host import KINDS
from lab.graph import check
from work.route import canonical,digest,commit_once


def names():
    yield 'key'
    yield 'grade-key'
    for g in range(16):
        for k in KINDS:
            for suffix in ('','-plan','-grade'):
                yield f'{g}-{k}{suffix}.json'


def run(action,root):
    path = root/'timing'
    dest = Path(__file__).with_name('inquiries.xz.b64')
    if action=='pack':
        raw = canonical({k:json.loads((path/k).read_bytes()) for k in names()})
        commit_once(dest,base64.encodebytes(lzma.compress(raw)))
    data = lzma.decompress(base64.decodebytes(dest.read_bytes()))
    items = json.loads(data)
    check(set(items)==set(names()) and action in ('pack','match','unpack'))
    path.mkdir(exist_ok=True,parents=True)
    for k in names():
        if action=='unpack':
            commit_once(path/k,canonical(items[k]))
        else:
            obj = json.loads((path/k).read_bytes())
            check(obj[0]==items[k][0] if k.endswith('.json') else obj==items[k])
    print(len(items),digest(data))


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
