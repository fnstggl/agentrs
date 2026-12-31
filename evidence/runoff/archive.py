"""Compact deterministic archive of paid lines, locks and deployment outcomes."""
import sys
from pathlib import Path
from work.route import canonical,digest
from prefill.select_data import read,run
from lab.graph import check
from .pilot import units

HOME = Path(__file__).with_name('paired')


def paths():
    for j,_ in enumerate(units()):
        for part in ('buy','lock','grade'):
            yield f'{j:03}.{part}'


def cases():
    data = read(HOME,paths)
    for j,ix in enumerate(units()):
        rows = []
        for part in ('buy','lock','grade'):
            row = data[f'{j:03}.{part}']
            check(row['ix']==list(ix) and digest(canonical(row['data']))==row['sha'])
            rows.append(row)
        yield rows


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),HOME,paths)
