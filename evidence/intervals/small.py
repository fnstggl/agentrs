"""Practice port. No target crosses the boundary."""
from random import Random
from .host import opening,require,ARITHMETIC


def investigate(i):
    rng = Random(14796350+i)
    terms = [(rng.sample(range(6),2),rng.choice(tuple(ARITHMETIC.values()))) for _ in range(4)]
    cascade = bool(rng.randrange(2))
    sign = 1-2*rng.randrange(2)
    paid = 0

    def ask(x):
        nonlocal paid
        require(type(x) is list and len(x)==8 and paid<32 and (paid>=2 or x==opening(paid)))
        paid += 1
        a,b = [],[]
        out = []
        for row in x:
            require(len(row)==6 and all(type(v) is int and -3<=v<=3 for v in row))
            g,p,h,q = (f(row[l],row[r]) for (l,r),f in terms)
            old = sum(a)
            if g>(0 if cascade else sum(b)):
                a.clear()
            a.append(p)
            if h>(sum(a) if cascade else old):
                b.clear()
            b.append(q)
            out.append(sign*(sum(a)-sum(b)))
        return out

    return ask
