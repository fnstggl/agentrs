"""Save paired public decisions and fit evidence. Verify hashes before reuse."""
from pathlib import Path
import json,sys
from work.route import digest,canonical
from lab.graph import check
from prefill.select_data import read,run
from .pilot import units

HOME = Path(__file__).with_name('paired')


def listing():
    for i,_ in enumerate(units()):
        for phase in ['infer','assess']:
            yield f'{i:03}.{phase}'


def pairs(root=None):
    data = read(HOME,listing) if root is None else None
    for i,ix in enumerate(units()):
        records = []
        for phase in ['infer','assess']:
            f = f'{i:03}.{phase}'
            row = data[f] if data else json.loads((root/f).read_bytes())
            check(row['ix']==list(ix) and row['sha']==digest(canonical(row['record'])))
            records.append(row)
        yield records


if __name__=='__main__':
    mode,root = sys.argv[1],Path(sys.argv[2])
    if mode=='match':
        for (a,b),(c,d) in zip(pairs(),pairs(root),strict=True):
            check(a['sha']==c['sha'] and b['sha']==d['sha'])
        print('120 unit pairs agree, excluding resource accounting')
    else:
        if mode=='pack':
            check(len(list(pairs(root)))==120)
        run(mode,root,HOME,listing)
