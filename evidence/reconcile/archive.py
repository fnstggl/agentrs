"""Compact public data only. JSON records and fingerprints, no tensors or logs."""
import base64
import json
import lzma
from pathlib import Path
import sys
from lab.graph import check
from work.route import canonical, commit_once, digest
from .trial import BUYERS, KINDS

MODES = ('live', 'parity', 'single', 'shuffled')
HERE = Path(__file__).parent
INDEX = HERE/'archive.json'


def names():
    for buyer in BUYERS:
        for section in ('base', 'post'):
            yield f'{section}/{buyer}.key'
        for section in ('base', 'post', 'scores'):
            for g in range(16):
                for k in KINDS:
                    yield f'{section}/{g}-{k}-{buyer}.json'
    for section in ('edits', 'values'):
        yield f'{section}/key'
        for g in range(16):
            for k in KINDS:
                yield f'{section}/{g}-{k}.json'
    for mode in MODES:
        yield f'train-{mode}/lock'
        yield f'train-{mode}/steps.json'
    yield from ('values/setup', 'practice/key', 'practice/index', 'practice/costs.json',
                'edits-meter-first/key', 'forced/key')
    for i in range(500):
        yield f'forced/{i}.json'


def summarize(folder):
    p = folder/'practice'
    idx = json.loads((p/'index').read_bytes())
    costs = []
    check(len(idx) == 500)
    for i, h in enumerate(idx):
        rows, timing = json.loads((p/f'{i}.json').read_bytes())
        check(len(rows) == 20 and digest(canonical(rows)) == h)
        costs.append(dict(timing, solves=sum(x['work'] for x in rows)))
    commit_once(p/'costs.json', canonical(costs))


def pack(folder):
    summarize(folder)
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
    if k.endswith('/steps.json'):
        return [[v[j] for j in ('block', 'grad', 'excess', 'sha')] for v in item]
    if k == 'practice/costs.json':
        return [v['solves'] for v in item]
    if k == 'values/setup':
        return None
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
            if k == 'edits-meter-first/key':
                continue  # Failed metering implementation predates the first saved trial.
            if k == 'practice/costs.json' and not path.exists():
                summarize(root)
            got = json.loads(path.read_bytes())
            if payload(k, got) != payload(k, data[k]):
                raise ValueError(k)
    print(action, len(data))


if __name__ == '__main__':
    run(sys.argv[1], Path(sys.argv[2]))
