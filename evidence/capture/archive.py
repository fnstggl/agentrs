"""Export only the acquisition, fit, support and deployment receipts."""
import base64
import lzma
import json
from pathlib import Path
import sys
from work.route import canonical,digest,commit_once
from .benchmark import load,check,DESIGNS,KINDS

HERE = Path(__file__).parent


def names():
    for design in (*DESIGNS,'extended'):
        phases = ['','judge16/','judge32/']
        if design!='extended':
            phases += ['support/fit/','support/16/','support/32/']
        for d in phases:
            path = d+design+'/'
            yield path+'key'
            for g in range(16):
                for k in KINDS if design!='extended' else KINDS[3:]:
                    yield path+f'{g}-{k}.json'


def pack(root):
    data = {f:load(root/f) for f in names()}
    check(len(data)==2043)
    blob = canonical(data)
    packed = lzma.compress(blob,preset=4)
    hashes = []
    for j in range(0,len(packed),350000):
        b = base64.encodebytes(packed[j:j+350000])
        commit_once(HERE/f'data-{len(hashes)}.xz.b64',b)
        hashes.append(digest(b))
    meta = dict(files=len(data),sha256=digest(blob),bytes=len(blob),parts=hashes)
    commit_once(HERE/'archive.json',canonical(meta)+b'\n')
    print(len(packed),digest(blob))


def archive():
    spec = load(HERE/'archive.json')
    data = []
    for i,h in enumerate(spec['parts']):
        b = (HERE/f'data-{i}.xz.b64').read_bytes()
        check(digest(b)==h)
        data.append(base64.decodebytes(b))
    blob = lzma.decompress(b''.join(data))
    check(len(blob)==spec['bytes'] and digest(blob)==spec['sha256'])
    rows = json.loads(blob)
    check(len(rows)==spec['files'] and set(rows)==set(names()))
    return rows


def run(action,root):
    if action=='pack':
        return pack(root)
    check(action in ('unpack','match'))
    data = archive()
    for name in names():
        dest = root/name
        if action=='unpack':
            dest.parent.mkdir(parents=True,exist_ok=True)
            commit_once(dest,canonical(data[name]))
        else:
            r = load(dest)
            check(r==data[name] if name.endswith('/key') else r[0]==data[name][0])
    print(action,len(data))


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
