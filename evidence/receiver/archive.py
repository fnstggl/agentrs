"""Pack versioned solver decisions and every cold deployment result."""
from pathlib import Path
import sys
from prefill.select_data import run,read
from .screen import BUYERS,KINDS

HOME = Path(__file__).with_name('records')


def paths():
    for phase in ('buy','16','32'):
        for b in BUYERS:
            base = f'{phase}/{b}/'
            yield base+'key'
            for g in range(16):
                for k in KINDS:
                    yield base+f'{g}-{k}.json'


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),HOME,paths)
