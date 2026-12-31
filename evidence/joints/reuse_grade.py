"""Reopen only the transported deployment and actual recipient evidence."""
import sys
from .judge import row
from .records import read,archive
from .recipient import FIRST


def main(b):
    t = read('recipient-'+b,FIRST)
    f = read('transfer-'+b,FIRST)
    g = read('goals-reuse',FIRST)
    archive('grade-transfer-'+b,
            lambda j,k:row(t[j,k],g[j,k],f[j,k],stages=(('8','8',8),)),first=FIRST)


if __name__=='__main__':
    main(sys.argv[1])
