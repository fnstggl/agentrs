from pathlib import Path
import sys
from prefill.select_data import read,run
from .host import KINDS
from .pair_data import HERE

HOME = HERE/'curve_records'


def paths():
    yield 'curve/key'
    for g in range(16):
        for k in KINDS:
            yield f'curve/{g}-{k}.json'


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),HOME,paths)
