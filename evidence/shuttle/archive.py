"""Pack deterministic records and original per-unit measurements. No executable objects."""
import base64
import json
import lzma
import sys
from pathlib import Path
from lab.graph import check
from work.route import canonical,commit_once,digest

BUYERS=('uniform','fixed','adaptive','dispute')
KINDS=('keep','recode','plain','memory','load')


def files():
    for g in range(8):
        for k in KINDS:
            for b in BUYERS:
                for alg in ('sat','factor'):
                    for f in ('pilot','scores'):
                        yield f'{f}/{g}-{k}-{b}-{alg}.json'
            if k not in ('keep','recode'):
                yield f'deletion/{g}-{k}.json'


def pack(root):
    payload=canonical({k:json.loads((root/k).read_bytes()) for k in files()})
    return base64.encodebytes(lzma.compress(payload))


def data():
    blob=base64.decodebytes(Path('shuttle/panel.xz.b64').read_bytes())
    body=json.loads(lzma.decompress(blob))
    check(set(body)==set(files()))
    return body


if __name__=='__main__':
    cmd,src=sys.argv[1:]
    path=Path(src)
    if cmd=='pack':
        blob=pack(path)
        commit_once(Path('shuttle/panel.xz.b64'),blob)
        print(len(blob),digest(blob))
    elif cmd=='unpack':
        records=data()
        for name in files():
            (path/name).parent.mkdir(exist_ok=True,parents=True)
            commit_once(path/name,canonical(records[name]))
    elif cmd=='match':
        for name,v in data().items():
            check(json.loads((path/name).read_bytes())[0]==v[0])
    else:
        raise ValueError(cmd)
