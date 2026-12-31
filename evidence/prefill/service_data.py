"""Archive the one and four deadline streams with observed charges."""
import sys
from pathlib import Path
from .archive import HERE,KINDS
from .select_data import run


def paths():
    yield 'service/key'
    yield 'service/setup'
    for g in range(16):
        for k in KINDS:
            yield f'service/{g}-{k}.json'


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),HERE/'requests',paths)
