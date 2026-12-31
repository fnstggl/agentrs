"""Only inspect the frozen program and the data for its fresh head."""
import sys
from .records import read,archive
from .judge import row


def main(b):
    t = read('tapes-'+b)
    f = read('forecast-'+b)
    goals = read('goals')
    archive('grade-forecast-'+b,lambda j,k:row(t[j,k],goals[j,k],f[j,k],
            (('16','16',16),('frozen','16',32))))


if __name__=='__main__':
    main(sys.argv[1])
