"""Reconstruct every service score and charged deadline from the public tapes."""
import base64
import json
import lzma
from pathlib import Path
from random import Random
import sys
from .archive import HERE, read
from .source import records, systems
from .service import ARMS
from work.route import canonical, commit_once, digest
from lab.graph import check

RAW = HERE/'service.xz.b64'


def files(src):
    return {f.stem:json.loads(f.read_bytes()) for f in sorted((src/'service').glob('*.json'))}


def clean(data):
    for case in data.values():
        for history in case['arms'].values():
            for row in history.values():
                for k in ('cpu', 'wall', 'peak'):
                    row.pop(k, None)
    return data


def assess(data):
    source = read()
    stat = {}
    check(len(data) == 64)
    for cnt, caps in [(1, [32]), (4, [4, 8, 16, 32])]:
        for k in ('range', 'peak'):
            for g in range(16):
                case = data[f'{g}-{k}-{cnt}']
                order = list(ARMS)
                Random(481210+g*64+cnt+int(k=='peak')).shuffle(order)
                check(case['order'] == order and set(case['arms']) == set(order))
                tape = source[f'base/{g}-{k}-active.json'][0]
                for arm in order:
                    item = stat.setdefault(f'{cnt}/{k}/{arm}', dict(cpu=0., wall=0., missed=0,
                                hits=[0]*cnt, calls=0, reuse=0, peak=0, saved=0))
                    total = 0.
                    failed = False
                    for i, n in enumerate(caps):
                        r = case['arms'][arm][str(n)]
                        if not failed:
                            check(r['prefix'] == digest(canonical(tape['paid'][:n])))
                            total += r['cpu']
                            failed = total > 5 or r['peak'] > 2**20 or r['saved'] > 4*2**20
                            for key in ('cpu', 'wall', 'calls', 'reuse'):
                                item[key] += r[key]
                            for key in ('peak', 'saved'):
                                item[key] = max(item[key], r[key])
                            if n >= 16 and arm in ('fresh', 'em'):
                                alias = 'live' if arm == 'fresh' else 'zero'
                                check(r['raw'] == source[f'values/{g}-{k}.json'][0][str(n)]['arms'][alias]['raw'])
                        check(failed == r['missed'])
                        y = records(systems(g)[k], 4250710+64*g+n, 64)[1]
                        check(case['targets'][str(n)] == y)
                        hits = 0 if failed else sum(a==b for a,b in zip(r['guesses'], y, strict=True))
                        check(hits == r['hits'])
                        item['hits'][i] += hits
                        item['missed'] += failed
    return dict(sha256=digest(RAW.read_bytes()), totals=stat)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'pack':
        commit_once(RAW, base64.encodebytes(lzma.compress(canonical(files(Path(sys.argv[2]))))))
    data = json.loads(lzma.decompress(base64.decodebytes(RAW.read_bytes())))
    print(json.dumps(assess(data), sort_keys=True, indent=1))
    if len(sys.argv) == 3 and sys.argv[1] == 'match':
        check(clean(data) == clean(files(Path(sys.argv[2]))))
