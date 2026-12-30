"""Compact public data only. JSON records and fingerprints, no tensors or logs."""
import base64
import json
import lzma
from pathlib import Path
import sys
from lab.graph import check
from work.route import canonical, commit_once, digest
from .report import BUYERS, TYPES

ONE = ('gaussian', 'untrained', 'after100', 'after1000', 'live', 'single', 'shuffled')
TWO = ('live', 'gaussian', 'shuffled')
HERE = Path(__file__).parent
INDEX = HERE/'archive.json'


def names():
    for path, labels in [('obs', BUYERS), ('pilot', BUYERS), ('transfer', ONE), ('anticipate', TWO)]:
        for label in (labels if path != 'pilot' else ('set',)):
            yield f'{path}/{label}.key'
        for g in range(16):
            for k in TYPES:
                for label in labels:
                    yield f'{path}/{g}-{k}-{label}.json'
    for g in range(16):
        for k in ('select', 'store'):
            yield f'upper/{g}-{k}.json'
    for mode in ('live', 'single', 'shuffled', 'parity'):
        yield f'{mode}/lock'
        yield f'{mode}/run.json'
    yield 'practice/index'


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


def payload(k, item):
    if k.endswith('/run.json'):
        return [[v[j] for j in ('key', 'step', 'loss', 'grad')] for v in item]
    if k.endswith('.json'):
        return item[0]
    return item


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
            if k == 'obs/fixed.key':
                # Original execution predates removal of one final blank line.
                f = 'aggregate/count_design.py'
                check(data[k][f] == digest(Path(f).read_bytes()+b'\n'))
                check(got[f] in (data[k][f], digest(Path(f).read_bytes())))
                got[f] = data[k][f]
            if payload(k, got) != payload(k, data[k]):
                raise ValueError(k)
    print(action, len(data))


if __name__ == '__main__':
    run(sys.argv[1], Path(sys.argv[2]))
