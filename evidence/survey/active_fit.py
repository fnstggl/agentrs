"""Re-use the full registered solver and grade paths on an additional paid schedule."""
import sys
from .records import archive,read
from .policy import SCHEDULES


def phases(b):
    from .correct import unit
    d=read('tapes-'+b)
    archive('phase-'+b,lambda g,k:unit(d[g,k]))


if __name__=='__main__':
    for b in sys.argv[1:]:
        if b not in SCHEDULES:
            raise ValueError(b)
        phases(b)
