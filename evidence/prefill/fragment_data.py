"""Transfer probes, transmitted payloads and fitted recipient grades."""
from pathlib import Path
import sys
from .archive import HERE,BUYERS,KINDS
from .select_data import run
from .recipient import FAMILIES

HOME = HERE/'fragments'


def paths():
    for phase in ('reuse','recipient'):
        yield f'{phase}/key'
        for b in BUYERS:
            for family in FAMILIES:
                for g in range(16):
                    for k in KINDS:
                        yield f'{phase}/{b}-{family}-{g}-{k}.json'


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),HOME,paths)
