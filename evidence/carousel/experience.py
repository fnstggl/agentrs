"""Practice callback. Sequences of four active commands followed by one reading."""
import numpy as np
from . import host,port
from .records import require,RULES


def start(h,b):
    r=np.random.default_rng([748213,h,b])
    private=[]
    orders=[]
    for _ in range(100):
        rows=[[0]+row+[0,0,0] for row in r.integers(-1,2,size=(6,4)).tolist()]
        private.append((rows,RULES[int(r.integers(2,5))],int(r.integers(7))))
        seq=[w.copy() for w in port.OPEN]
        for j in range(22):
            if j<14 and b%2:
                c=int(r.integers(1,5))
                mask=int(r.integers(1,32))
                q=[c*((mask>>i)&1) for i in range(5)]
            else:
                q=r.integers(5,size=5).tolist()
            seq.append(q+[int(r.integers(13))])
        for i,w in enumerate(seq):
            port.order(i,w)
        orders.append(seq)
    consumed=0
    def reveal(n):
        nonlocal consumed
        require((consumed,n) in ((0,16),(16,24)),'practice arrival')
        y=[[host.answer(d,w)for w in x[consumed:n]] for d,x in zip(private,orders,strict=True)]
        consumed=n
        return np.array(y,np.int8)
    return np.array(orders,np.int8),reveal
