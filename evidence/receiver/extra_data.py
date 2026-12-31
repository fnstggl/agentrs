"""Public late diagnostics, fresh transfers and service decisions, including costs."""
from pathlib import Path
import sys
from prefill.select_data import read,run
from .host import KINDS

HERE = Path(__file__).parent


def listing(name):
    def paths():
        for phase in (('late','random-again') if name=='late' else (name,)):
            yield f'{phase}/key'
            if name!='late':
                yield f'{phase}/setup'
            for g in range(16):
                for k in (KINDS[3:] if name=='carry' else KINDS):
                    yield f'{phase}/{g}-{k}.json'
    return paths


def home(name):
    return HERE/(name+'_records')


def dataset(name):
    return read(home(name),listing(name))


if __name__=='__main__':
    name,action,root = sys.argv[1:]
    if name not in ('late','carry','serve'):
        raise ValueError(name)
    run(action,Path(root),home(name),listing(name))
