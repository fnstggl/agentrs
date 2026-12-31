"""Same independent conventional decoders for all four paid schedules."""
import sys
from .records import read,archive
from .fit import unit

RIVALS=('challenger','quota')


if __name__=='__main__':
    for name in sys.argv[1:]:
        tape=read('buy-'+name)
        archive('rivals-'+name,lambda g,k:unit(tape[g,k],RIVALS))
