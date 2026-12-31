"""Only the practice receipts are visible to the estimator."""
import gzip
import json
from .predicate import practice
from .records import ROOT, CACHE, path, digest, canonical, commit_once, require, measure


def main():
    rows = []
    data = json.loads(gzip.decompress(path('practice').read_bytes()))
    require([a['h'] for a in data]==list(range(8)),'roster')
    for a in data:
        h = a['h']
        key = digest(canonical(a))
        f = CACHE/'learn'/f'{h}.json'
        if not f.exists():
            f.parent.mkdir(exist_ok=True,parents=True)
            out,cost = measure(practice,h,a['x'],a['y'])
            commit_once(f,canonical(dict(out,cost=cost,source=key)))
        row = json.loads(f.read_bytes())
        require(row['h']==h and row['source']==key,'source')
        rows.append(row)
        print(h,[round(v,4) for v in row['priors']['late']])
    commit_once(ROOT/'learning.json',canonical(rows)+b'\n')


if __name__=='__main__':
    main()
