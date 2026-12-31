"""Small deterministic exports of measured development data, no model files."""
import base64
import json
import lzma
from pathlib import Path
import sys
from lab.graph import check
from work.route import canonical, commit_once, digest
from .trial import DESIGNS,KINDS

HERE = Path(__file__).parent
SPLITS = ('practice','choices')


def names(split):
    check(split in SPLITS)
    if split=='practice':
        for f in ('key','index'):
            yield 'lessons/'+f
        for j in range(500):
            yield f'lessons/{j}.json'
        for mode in ('live','parity','blind','separate','shuffled'):
            for f in ('lock','steps.json'):
                yield f'joint-{mode}/{f}'
    else:
        for buyer in DESIGNS:
            for phase in ('pick','replay','grade16','grade32'):
                folder = f'paired/{phase}/{buyer}'
                yield f'{folder}/key'
                for g in range(16):
                    for k in KINDS:
                        yield f'{folder}/{g}-{k}.json'


def pack(split,root):
    paths = list(names(split))
    data = {k:json.loads((root/k).read_bytes()) for k in paths}
    check(len(data)==len(paths))
    blob = canonical(data)
    compressed = lzma.compress(blob,preset=3)
    parts = []
    for i in range(0,len(compressed),350000):
        payload = base64.encodebytes(compressed[i:i+350000])
        commit_once(HERE/f'{split}-{len(parts)}.xz.b64',payload)
        parts.append(digest(payload))
    info = dict(files=len(data),bytes=len(blob),sha256=digest(blob),chunks=parts)
    commit_once(HERE/f'{split}.json',canonical(info)+b'\n')
    print(split,len(compressed),digest(blob))


def read(split):
    check(split in SPLITS)
    spec = json.loads((HERE/f'{split}.json').read_bytes())
    blocks = []
    for i,h in enumerate(spec['chunks']):
        block = (HERE/f'{split}-{i}.xz.b64').read_bytes()
        check(digest(block)==h)
        blocks.append(base64.decodebytes(block))
    blob = lzma.decompress(b''.join(blocks))
    check(len(blob)==spec['bytes'] and digest(blob)==spec['sha256'])
    data = json.loads(blob)
    check(len(data)==spec['files'] and set(data)==set(names(split)))
    return data


def measured(k,x):
    if k.endswith('/steps.json'):
        return [{n:v for n,v in row.items() if n not in ('read','update','peak')} for row in x]
    if k.endswith('.json'):
        check(len(x)==2)
        return x[0]
    return x


def run(action,split,root):
    if action=='pack':
        return pack(split,root)
    check(action in ('match','unpack'))
    data = read(split)
    for k in names(split):
        p = root/k
        if action=='unpack':
            p.parent.mkdir(exist_ok=True,parents=True)
            commit_once(p,canonical(data[k]))
        else:
            check(measured(k,json.loads(p.read_bytes()))==measured(k,data[k]))
    print(action,split,len(data))


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
