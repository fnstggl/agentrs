"""Regrade every served request and check program identity on recorded cache hits."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
import json
import base64
import lzma
from lab.mixture import words
from lab.graph import check
from work.route import canonical, digest, commit_once
from .archive import read
from .plant import answers, systems

ARCHIVE = Path(__file__).with_name('requests.xz.b64')


def report(root=None):
    stream = read()
    units = [f'{g}-{k}-{p}' for g in range(16) for k in ('select', 'store') for p in (1, 4)]
    if root is not None:
        raw = {key: json.loads((root/(key+'.json' if key != 'lock' else key)).read_bytes())
               for key in units+['lock']}
        commit_once(ARCHIVE, base64.encodebytes(lzma.compress(canonical(raw))))
    data = json.loads(lzma.decompress(base64.decodebytes(ARCHIVE.read_bytes())))
    check(set(data) == set(units+['lock']))
    for f, sha in data['lock']['files'].items():
        check(digest(Path(f).read_bytes()) == sha)
    results = defaultdict(Counter)
    methods = ('raw', 'incremental', 'hard', 'fresh', 'memo', 'guard', 'gaussian')
    for tag in units:
        g, law, count = tag.split('-')
        r = data[tag]
        paid = stream[f'obs/{g}-{law}-integrated.json'][0]['rows']
        check(r['paid'] == digest(canonical(paid)) and sorted(r['order']) == sorted(methods))
        for method in methods:
            total = results[count+'-'+method]
            history = r['decisions'][method]
            old = None
            for n in ([4, 8, 16, 32] if count == '4' else [32]):
                goals = words(971833+100*int(g)+n, 16, 8)
                y = [answers(systems(int(g))[law], w) for w in goals]
                s = history[str(n)]
                check(r['queries'][str(n)] == y)
                if 'guess' in s:
                    check(s['prefix'] == digest(canonical(paid[:n])))
                    total['cpu'] += s['cpu']
                    total['wall'] += s['wall']
                    total['state'] = max(total['state'], s['saved'])
                    total['peak_kib'] = max(total['peak_kib'], s['peak_kib'])
                    total['reuses'] += s['reused']
                    if s['reused']:
                        check(old is not None and s['digest'] == old['digest']
                              and s['search'] is None and method in ('memo', 'guard'))
                    if n >= 16 and not s['reused']:
                        label = 'gaussian' if method == 'gaussian' else 'live'
                        if method in ('raw', 'incremental', 'hard'):
                            m = 'hard' if method == 'hard' else 'raw'
                            known = stream[f'pilot/{g}-{law}-integrated.json'][0][str(n)]['graphs'][m]
                        else:
                            known = stream[f'transfer/{g}-{law}-{label}.json'][0][str(n)]
                        check(s['digest'] == known['raw'])
                    old = s
                correct = 0 if s['missed'] else sum(a == b for a, b in zip(s['guess'], y, strict=True))
                check(s['hits'] == correct)
                total[law+str(n)] += correct
                total['missed'] += s['missed']
    return results


if __name__ == '__main__':
    print(canonical(report(Path(sys.argv[1]) if sys.argv[1:] else None)).decode())
