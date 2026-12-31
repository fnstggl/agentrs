"""Retain the complete paid-distance witnesses without host information."""
from collections import Counter
import json
from pathlib import Path
import sys
from lab.graph import check
from work.route import canonical,commit_once,digest
from .trial import DESIGNS,load

DEST = Path(__file__).with_name('distances.json')


def names():
    yield 'key'
    for d in DESIGNS:
        for g in range(16):
            yield f'{d}-{g}.json'


def counts(rows):
    counter = Counter()
    work = Counter()
    for name,r in rows.items():
        if name=='key':
            continue
        result,bill = r
        work['cpu'] += bill['elapsed'][0]
        work['peak_kib'] = max(work['peak_kib'],bill['peak'])
        for body in result.values():
            for a in body.values():
                if 'exact' in a:
                    counter['exact'] += 1
                    continue
                original = a['witness'][a['original']]
                start = str(original['cost']) if original else 'none'
                best = min(v['cost'] for v in a['witness'] if v)
                counter[f'{start}-{best}'] += 1
                work.update(dict(zip(('pruned','tried','ticks','words','feasible'),a['work'],strict=True)))
                work['signed_pairs'] += a['pairs']
    check(sum(counter.values())==480)
    return dict(distance=counter,work=work)


def run(action,root):
    if action=='pack':
        rows = {k:load(root/k) for k in names()}
        commit_once(DEST,canonical(dict(records=rows,**counts(rows)))+b'\n')
    data = load(DEST)
    check(action in ('pack','unpack','match') and set(data['records'])==set(names()))
    check(data==dict(records=data['records'],**counts(data['records'])))
    if action=='unpack':
        root.mkdir(parents=True,exist_ok=True)
    for k,row in data['records'].items():
        if action=='unpack':
            commit_once(root/k,canonical(row))
        else:
            test = load(root/k)
            check(row==test if k=='key' else row[0]==test[0])
    print(json.dumps(counts(data['records']),sort_keys=True),digest(DEST.read_bytes()))


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
