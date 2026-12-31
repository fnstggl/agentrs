"""Independent cold starts. Two reports share search and are each charged for it."""
from .fit import prefix
from .stable import solve_report
from .records import read, archive, measure, require
from lab.telemetry import build
import sys


def refine(tape):
    arms = {}
    for n,tag in [(16,''),(32,'-cold')]:
        x,y = prefix(tape,n)
        (selected,work),search = measure(solve_report,x,y)
        require(list(selected)==work['project'],'projection')
        for label,which in [('stable','project'),('peak','map')]:
            posted,edges = work[which]
            raw,bill = measure(lambda:build(posted,edges).dump())
            cost = {k:bill[k]+search[k] for k in ('cpu','wall')}
            cost['kib'] = max(bill['kib'],search['kib'])
            arms[label+tag] = dict(posted=posted,edges=edges,raw=raw,work=work,
                                   cost=cost,shared=search,emission=bill)
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=arms)


if __name__=='__main__':
    buyer = sys.argv[1]
    tapes = read('tapes-'+buyer)
    archive('refine-'+buyer,lambda g,k:refine(tapes[g,k]))
