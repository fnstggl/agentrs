"""Pack only public measurements, excluding every binary and optimizer state."""
from pathlib import Path
import sys
from prefill.select_data import run,read
from .host import KINDS

HERE = Path(__file__).parent
ADDED = ('seek','toggle')
BUYERS = ('fixed','entropy')+ADDED
MODES = ('live','parity','single','shuffled','blind','answer')


def files(phases,buyers):
    for phase in phases:
        for b in buyers:
            base = f'{phase}/{b}/'
            yield base+'key'
            if phase in ('construct','buy','16','32'):
                yield base+'setup'
            for g in range(16):
                for k in KINDS:
                    yield base+f'{g}-{k}.json'


def training():
    yield 'practice/key'
    yield 'practice/index'
    for j in range(500):
        yield f'practice/{j}.json'
    for mode in MODES:
        yield f'paired-{mode}/lock'
        yield f'paired-{mode}/steps.json'


def active():
    yield from files(('buy','16','32'),ADDED)


def artifacts():
    yield from files(('construct','execute16','execute32'),BUYERS)


SETS = dict(experience=training,adaptive=active,programs=artifacts)


def dataset(name):
    return read(HERE/name,SETS[name])


if __name__=='__main__':
    name,action,root = sys.argv[1:]
    run(action,Path(root),HERE/name,SETS[name])
