"""Add the stable posterior to every comparison, retaining the archived competitors."""
from .records import measure,archive,read,canonical,digest
from .solve import emit
from .phase import solve
from .grade import BUYERS


def unit(t):
    arms,log={},{}
    for n,tag in [(16,''),(32,'-cold')]:
        a,d=t['x'][:n],t['y'][:n]
        (spec,detail),fee=measure(solve,a,d)
        v,c=measure(emit,spec)
        bill=dict(cpu=fee['cpu']+c['cpu'],wall=fee['wall']+c['wall'],kib=max(fee['kib'],c['kib']))
        arms['phase'+tag]=dict(v,fit=fee,emission=c,cost=bill)
        log[str(n)]=dict(prefix=digest(canonical([a,d])),phase=detail)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,log=log)


if __name__=='__main__':
    for b in BUYERS:
        tapes=read('tapes-'+b)
        archive('phase-'+b,lambda g,k:unit(tapes[g,k]))
