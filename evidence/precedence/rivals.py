"""Independent population reconstruction on all ordinary and adaptive words."""
import sys
from .fit import run

RIVALS=('rival',)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name,RIVALS,'rivals')
