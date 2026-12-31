"""Compact, deterministic scientific records. Exclude all optimizer and weight files."""
import base64
import json
import lzma
from pathlib import Path
import sys
from work.route import canonical,commit_once,digest
from .archive import HERE,load,check,BUYERS,KINDS

MODES = ('live','parity','individual','blind','shuffled')
PHASES = ('effects','eval16','eval32')
HOME = HERE/'learned'


def paths():
    yield 'lessons/key'
    yield 'lessons/index'
    for j in range(500):
        yield f'lessons/{j}.json'
    for mode in MODES:
        yield f'effect-{mode}/lock'
        yield f'effect-{mode}/steps.json'
    for phase in PHASES:
        for b in BUYERS:
            folder = f'{phase}/{b}'
            yield folder+'/key'
            if phase=='effects':
                yield folder+'/setup'
            for g in range(16):
                for k in KINDS:
                    yield f'{folder}/{g}-{k}.json'


def pack(root):
    HOME.mkdir(exist_ok=True)
    rows = {f:load(root/f) for f in paths()}
    raw = canonical(rows)
    zipped = lzma.compress(raw,preset=4)
    pieces = []
    for j in range(0,len(zipped),350000):
        part = base64.encodebytes(zipped[j:j+350000])
        commit_once(HOME/f'{len(pieces)}.xz.b64',part)
        pieces.append(digest(part))
    commit_once(HOME/'manifest.json',canonical(dict(files=len(rows),sha=digest(raw),size=len(raw),
                                                    pieces=pieces))+b'\n')
    print(len(rows),len(raw),len(zipped),digest(raw))


def read():
    index = load(HOME/'manifest.json')
    data = []
    for i,tag in enumerate(index['pieces']):
        part = (HOME/f'{i}.xz.b64').read_bytes()
        check(digest(part)==tag)
        data.append(base64.decodebytes(part))
    raw = lzma.decompress(b''.join(data))
    check(len(raw)==index['size'] and digest(raw)==index['sha'])
    rows = json.loads(raw)
    check(set(rows)==set(paths()) and len(rows)==index['files'])
    return rows


def scientific(name,row):
    if name.endswith('/steps.json'):
        return [{k:v for k,v in s.items() if k not in ('read','update','peak')} for s in row]
    if name.endswith('/setup'):
        return None
    return row[0] if name.endswith('.json') else row


def run(action,root):
    if action=='pack':
        return pack(root)
    check(action in ('unpack','match'))
    rows = read()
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
