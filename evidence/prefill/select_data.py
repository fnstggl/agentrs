"""Compact, deterministic scientific records. Exclude all optimizer and weight files."""
import base64
import json
import lzma
from pathlib import Path
import sys
from work.route import canonical,commit_once,digest
from .archive import HERE,load,check,BUYERS,KINDS

MODES = ('live','parity','individual','blind','shuffled','predictive')
PHASES = ('select','judge16','judge32')
HOME = HERE/'selective'


def paths():
    yield 'options/key'
    yield 'options/index'
    for j in range(500):
        yield f'options/{j}.json'
    for mode in MODES:
        yield f'select-{mode}/lock'
        yield f'select-{mode}/steps.json'
    for phase in PHASES:
        for b in BUYERS:
            folder = f'{phase}/{b}'
            yield folder+'/key'
            if phase=='select':
                yield folder+'/setup'
            for g in range(16):
                for k in KINDS:
                    yield f'{folder}/{g}-{k}.json'
    for phase in ('controls','replacement','followup'):
        yield f'{phase}/key'
        for b in BUYERS:
            for g in range(16):
                for k in KINDS:
                    yield f'{phase}/{b}-{g}-{k}.json'
    yield 'consequences/key'
    for k in KINDS[:3]:
        yield f'consequences/fixed-0-{k}.json'


def pack(root,home,listing):
    home.mkdir(exist_ok=True)
    rows = {f:load(root/f) for f in listing()}
    raw = canonical(rows)
    zipped = lzma.compress(raw,preset=4)
    pieces = []
    for j in range(0,len(zipped),350000):
        part = base64.encodebytes(zipped[j:j+350000])
        commit_once(home/f'{len(pieces)}.xz.b64',part)
        pieces.append(digest(part))
    commit_once(home/'manifest.json',canonical(dict(files=len(rows),sha=digest(raw),size=len(raw),
                                                    pieces=pieces))+b'\n')
    print(len(rows),len(raw),len(zipped),digest(raw))


def read(home,listing):
    index = load(home/'manifest.json')
    data = []
    for i,tag in enumerate(index['pieces']):
        part = (home/f'{i}.xz.b64').read_bytes()
        check(digest(part)==tag)
        data.append(base64.decodebytes(part))
    raw = lzma.decompress(b''.join(data))
    check(len(raw)==index['size'] and digest(raw)==index['sha'])
    rows = json.loads(raw)
    check(set(rows)==set(listing()) and len(rows)==index['files'])
    return rows


def scientific(name,row):
    if name.endswith('/steps.json'):
        return [{k:v for k,v in s.items() if k not in ('read','update','peak')} for s in row]
    if name.endswith('/setup'):
        return None
    return row[0] if name.endswith('.json') else row


def run(action,root,home=HOME,listing=paths):
    if action=='pack':
        return pack(root,home,listing)
    check(action in ('unpack','match'))
    rows = read(home,listing)
    for f,row in rows.items():
        dest = root/f
        if action=='unpack':
            dest.parent.mkdir(exist_ok=True,parents=True)
            commit_once(dest,canonical(row))
        else:
            check(scientific(f,load(dest))==scientific(f,row))
    print(action,len(rows))


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
