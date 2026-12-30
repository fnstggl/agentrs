"""Evaluator only. Nothing about an instruction is returned except an observed bit."""
from random import Random
from unicodedata import normalize,combining
from itertools import permutations
KINDS=('integer','unicode','keep','inverse')
def sample(seed,length=12,count=32,block='tape'):
    r=Random(f'suffix/{block}/{seed}')
    return [tuple(r.randrange(4) for _ in range(length)) for _ in range(count)]

def menu():
    return [(p,q) for p,q in permutations(range(2,10),2)]

def arithmetic(w,p,q,decoder):
    x=y=0
    out=[]
    for i,c in enumerate(w):
        a=decoder[c]
        x+= (a&1)<<i
        y+= (a>>1)<<i
        out.append(((p*x+q*y)>>i)&1)
    return tuple(out)

def oracle(seed,kind):
    r=Random(f'suffix/device/{seed}')
    decoder=r.sample(range(4),4)
    if kind in ('keep','inverse'):
        return lambda w:tuple((x&1)^int(kind=='inverse') for x in w)
    if kind=='integer':
        p,q=r.choice(menu())
        return lambda w:arithmetic(w,p,q,decoder)
    if kind!='unicode':raise ValueError(kind)
    starters='abcdeghknorstuyz'
    marks=[chr(i) for i in range(0x300,0x337)]
    combos=[(x,m) for x in starters for m in marks if len(normalize('NFC',x+m))==1]
    a,b=r.choice(combos)
    c=r.choice([x for x in starters if x!=a])
    d=r.choice([m for m in marks if combining(m)!=combining(b)])
    keys=[(a,b,c,d)[j] for j in decoder]
    def read(w):
        out=[]
        s=''
        for j in w:
            s+=keys[j]
            out.append(ord(normalize('NFC',s)[-1])&1)
        return tuple(out)
    return read
