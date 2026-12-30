"""A toy bank of pneumatic chambers, 16 switches, one gauge. No component readback."""
from random import Random

N=16
ALL=(1<<N)-1

def assembly(seed,kind):
    g=Random(seed)
    before=[(1<<g.randrange(N),1<<g.randrange(N))]
    # ensure donor never tries to fill and exhaust together
    before=[(before[0][0],before[0][0])]
    valve=g.randrange(N)
    def sets(count,wide):
        out=[]
        while len(out)<count:
            extra=g.sample([j for j in range(N) if j!=valve],g.randint(1,wide))
            m=sum(1<<i for i in extra+[valve])
            if m not in out and all(m&x not in (x,m) for x in out):
                out.append(m)
        return out
    if kind in ('keep','reverse'):return before,before
    count=2 if kind=='train' else 3
    a,b=sets(count,3),sets(count,3)
    if kind=='swap':b=b[1:]+b[:1]
    if kind=='shared':a[1]=a[0]
    return before,before+list(zip(a,b))

def device(wiring,reverse=False):
    def measure(commands):
        out=[]
        full=set()
        for w in commands:
            for i,(inlet,outlet) in enumerate(wiring):
                if not outlet&w:full.discard(i)
                elif w&inlet==inlet:full.add(i)
            out.append(len(wiring)-len(full) if reverse else len(full))
        return out
    return measure

def sweep(g):
    now=0
    xs=[]
    for _ in range(2):
        for j in g.sample(range(N),N):
            now^=1<<j
            xs.append(now)
    return xs

def setup(seed):
    g=Random(20003+seed)
    return [sweep(g) for _ in range(8)]

def free(g,length=32):
    w=g.randint(0,ALL)
    xs=[]
    for _ in range(length):
        if g.randrange(4)==0:w=g.randint(0,ALL)
        else:w^=1<<g.randrange(N)
        xs.append(w)
    return xs

def test(seed,n):
    return [free(Random(seed*1009+101*i+517)) for i in range(n)]

def instrument(seed,kind):
    donor,G=assembly(seed,kind)
    # Two new fault modes. The first filling cycle remains normal.
    # Only the diagnostic fixture has the location or its behavior.
    j=1+Random(seed*5+73).randrange(max(1,len(G)-1))
    def measure(words):
        out=[]
        full=set()
        spent=False
        last=False
        armed=False
        for w in words:
            for i,(inlet,outlet) in enumerate(G):
                ready=w&inlet==inlet
                if w&outlet==0:
                    if i==j and i in full:
                        spent=True
                        armed=False
                    full.discard(i)
                elif ready:
                    if i==j and spent and kind=='retry':
                        if armed and not last:
                            full.add(i)
                        armed=True
                    elif i!=j or not spent or kind!='confirm' or last:
                        full.add(i)
                if i==j:last=ready
            out.append(len(G)-len(full) if kind=='reverse' else len(full))
        return out
    return donor,measure,G,j
