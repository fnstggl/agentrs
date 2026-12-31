"""Compressed actions, response commitments, all generated candidates, refits and grades."""
import sys
from pathlib import Path
from lab.graph import check
from prefill.select_data import run,read
from work.route import canonical,digest
from .host import KINDS
from .inquire import BUYERS

HOME = Path(__file__).with_name('inquiry')
BASE = ('paid','learn','score','reset')
EXTRA = ('local','16','32','compare')


def paths():
    for i in range(400):
        for phase in BASE+(EXTRA if i<80 else ()):
            yield f'{i:03}.{phase}'


def units():
    data = read(HOME,paths)
    for i in range(400):
        ix = [83100+i%80//5,KINDS[i%5],BUYERS[i//80]]
        parts = {s:data[f'{i:03}.{s}'] for s in BASE+(EXTRA if i<80 else ())}
        for r in parts.values():
            check(r['ix']==ix and r['sha']==digest(canonical(r['data'])))
        for s in ('paid','learn'):
            check(parts[s]['sha']==parts['reset']['data'][s])
        yield i,ix,parts


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),HOME,paths)
