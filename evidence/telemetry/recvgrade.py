"""Fresh grading of replacement loggers at six commissions."""
import sys
from .records import read, measure, archive, eligible, canonical, digest, require
from .grade import scores
from .interface import history, prices

FIRST = 361500


def grade(tape,record,goal):
    x,y = tape['x'],tape['y']
    history(x,y,6)
    require(tape['prices']==prices(6),'bill')
    require(digest(canonical([x,y]))==record['sha']==tape['sha'],'order')
    a = {}
    for name,item in record['arms'].items():
        ok = eligible(item['cost']) and eligible(tape['cost'],10)
        stats,cost = measure(scores,item['raw'],x,y,goal,ok)
        a[name] = dict(stats,cost=cost)
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=a)


if __name__=='__main__':
    stem = sys.argv[1]
    inputs = [read(stage,FIRST) for stage in ['receive-'+stem,'recvfit-'+stem,'receiver-goals']]
    archive('recvgrade-'+stem,lambda g,k:grade(*(r[g,k] for r in inputs)),first=FIRST)
