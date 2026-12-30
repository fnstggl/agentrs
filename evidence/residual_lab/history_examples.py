"""Archive the delayed-pulse exploratory witnesses and original checks."""
from .exhaust import *
from .practice import dump
def pulses():
    for L in [3,4,5,6]:
        e=[((s+1)%L,0) for s in range(L)]
        o=[(0,int(s==L-1)) for s in range(L)]
        for limit in ([32,*range(9,19)] if L==3 else [32]):
            m=Learner(2,limit,author(e,o))
            status=m.run(short_first())
            yield dict(L=L,n=limit,states=len(m.prefix),axes=m.axes,status=status,
                       miss=compare(m.graph,e,o),consistent=m.valid(),changes=m.changes)
if __name__=='__main__':
    for r in pulses():print(json.dumps(r))
