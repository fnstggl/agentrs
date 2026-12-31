"""Deterministic reconstruction of later receiver diagnostics and policy decisions."""
from pathlib import Path
import sys
from prefill.select_data import run,read
from .host import KINDS
from .pair_data import HERE,BUYERS

FIVE = BUYERS+('approval',)


def learning():
    yield 'outlook/key'
    yield 'outlook/index'
    for j in range(500):
        yield f'outlook/{j}.json'
    for prefix in ('cost-','cost63-'):
        for mode in ('live','parity','shuffled'):
            yield prefix+mode+'/lock'
            yield prefix+mode+'/steps.json'


def trials(phases,buyers):
    for phase in phases:
        for b in buyers:
            base = phase+'/'+b+'/'
            yield base+'key'
            for g in range(16):
                for k in KINDS:
                    yield base+f'{g}-{k}.json'


def direct():
    yield from trials(('buy','16','32'),('approval',))


def proposal():
    yield from trials(('pool',),FIVE)


def outcome():
    yield from trials(('cold16','cold32'),FIVE)


SETS = dict(risk=learning,direct=direct,offers=proposal,terminal=outcome)


def dataset(name):
    return read(HERE/name,SETS[name])


if __name__=='__main__':
    name,action,root = sys.argv[1:]
    run(action,Path(root),HERE/name,SETS[name])
