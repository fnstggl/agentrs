"""Black-box scalar mixer. One query returns exactly one symbol."""
from random import Random

def instrument(i,a,b):
    if i==0: return (a+b)%11
    if i==1: return abs(a-b)
    if i==2: return ((a+b)*6)%11
    raise ValueError

def install(seed):
    r=Random(seed)
    ids=list(range(3))
    r.shuffle(ids)
    channels=list(range(64))
    r.shuffle(channels)
    def call(i,a,b):
        return instrument(ids[i],a,b)
    # Each row drives all leads. Commissioning can drive eight groups.
    def row(level):
        step=8>>level
        x=[0]*64
        for i in range(0,64,step):
            v=r.randrange(11)
            for j in channels[i:i+step]:
                x[j]=v
        return x
    initial=[row(0) for _ in range(8)]
    pool=[[row(i) for _ in range(24)] for i in (1,2,3)]
    tail=[row(3) for _ in range(16)]
    return call,initial,pool,tail,channels,ids

def task(seed,kind):
    _,_,_,_,order,ids=install(seed)
    r=Random(seed+739)
    a,b,c,d=[order[8*i+r.randrange(8)] for i in r.sample(range(8),4)]
    donor=(ids.index(0),a,b)
    if kind=='twin':
        a,b,c,d=[order[order.index(i)^7] for i in (a,b,c,d)]
    if kind=='hidden':
        b=order[order.index(a)^3]
    def read(x):
        if kind in ('peak','hidden'): return max(x[a],x[b])
        if kind in ('cascade','twin'):
            return abs(x[d]-((6*(x[c]+abs(x[a]-x[b])))%11))
        if kind=='keep':return (x[a]+x[b])%11
        if kind=='relabel':return 10-(x[a]+x[b])%11
        if kind=='missing':return sorted((x[a],x[b],x[c]))[1]
        if kind=='practice':return abs(x[a]-(x[b]+x[c])%11)
        raise ValueError(kind)
    return donor,read,(a,b,c,d)
