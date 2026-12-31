"""Compact public data only. JSON records and fingerprints, no tensors or logs."""
import base64
import json
import lzma
from pathlib import Path
import sys
from lab.graph import check
from work.route import canonical, commit_once, digest
from .trial import BUYERS, KINDS

HERE = Path(__file__).parent
INDEX = HERE/'archive.json'


def names():
    for b in BUYERS:
        yield f'{b}/key'
        yield f'union/{b}/key'
        for g in range(16):
            for k in KINDS:
                yield f'{b}/{g}-{k}.json'
                yield f'{b}/{g}-{k}-grade.json'
                yield f'union/{b}/{g}-{k}.json'
    yield 'extended/key'
    for g in range(16):
        for k in KINDS[3:]:
            yield f'extended/{g}-{k}.json'


def pack(folder):
    data = {k: json.loads((folder/k).read_bytes()) for k in names()}
    blob = canonical(data)
    compressed = lzma.compress(blob, preset=5)
    pieces = []
    for i in range(0, len(compressed), 350000):
        part = base64.encodebytes(compressed[i:i+350000])
        commit_once(HERE/f'measurements-{len(pieces)}.xz.b64', part)
        pieces.append(digest(part))
    index = dict(files=len(data), sha256=digest(blob), bytes=len(blob), chunks=pieces)
    commit_once(INDEX, canonical(index)+b'\n')
    print(len(compressed), digest(blob))


def read():
    index = json.loads(INDEX.read_bytes())
    parts = []
    for i, expected in enumerate(index['chunks']):
        part = (HERE/f'measurements-{i}.xz.b64').read_bytes()
        check(digest(part) == expected)
        parts.append(base64.decodebytes(part))
    blob = lzma.decompress(b''.join(parts))
    check(digest(blob) == index['sha256'] and len(blob) == index['bytes'])
    data = json.loads(blob)
    check(set(data) == set(names()) and len(data) == index['files'])
    return data


def run(action, root):
    if action == 'pack':
        return pack(root)
    check(action in ('match', 'unpack'))
    data = read()
    for k in names():
        path = root/k
        if action == 'unpack':
            path.parent.mkdir(exist_ok=True, parents=True)
            commit_once(path, canonical(data[k]))
        else:
            got = json.loads(path.read_bytes())
            if k.endswith('.json'):
                check(got[0] == data[k][0])
            else:
                check(got == data[k])
    print(action, len(data))


if __name__ == '__main__':
    run(sys.argv[1], Path(sys.argv[2]))
